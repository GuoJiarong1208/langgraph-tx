# 系统架构与实现细节

## 1. 总体架构与模块划分

### 运行时分层架构

![langgraph-tx 分层架构](figures/architecture.svg)

### 模块组成

核心代码位于 `src/agentos/`（10 个模块、1,992 行），公开 API 统一从 `agentos` 导出（`src/agentos/__init__.py`）：

| 模块 | 行数 | 职责与核心类型 |
| --- | ---: | --- |
| `models.py` | 114 | JSON 值校验（拒绝非有限浮点与非字符串键）及不可变数据结构：`Snapshot`、`SetValue`、`AddValue`、`FieldChange`、`Conflict`、`MergeRequest`、`CommitResult`、`CommitMetrics` |
| `tracker.py` | 94 | 节点快照代理 `StateTracker` 与上下文变量 `current_tracker()`，自动记录读集、写集与字段集合依赖 |
| `coordinator.py` | 152 | 提交协调器 `CommitCoordinator`，负责版本检查、调用合并器、执行同步业务约束与累计提交统计 |
| `mergers.py` | 199 | 三类确定性合并器（`QuotaMerger`、`DictPathMerger`、`PythonASTMerger`）与数值约束工厂（`nonnegative`、`at_most`） |
| `store.py` | 344 | `MemoryStore` 与 `SQLiteStore`（WAL 模式、五张事务表、独占租约与非阻塞等待） |
| `recovery.py` | 407 | `RecoveryPolicy`、`IncrementalRepairer`、`Attempt`、`Intent`、`RepairRequest`、`RepairAnswer`、`merge_commit_records` |
| `tools.py` | 233 | `ToolStagingProxy`、`ReadTool`、`WriteTool`、`file_export`、`python_validator`、`apply_json_changes`、`merge_json`、`merge_python` |
| `delivery.py` | 300 | 后台交付执行器 `DeliveryWorker`，以及面向受控远端服务的 `HTTPService`、`HTTPDestination` |
| `langgraph.py` | 68 | `@concurrent_node` 装饰器，将并发提交与恢复机制接入 LangGraph 异步节点 |
| `__init__.py` | 81 | 包级导出入口与作者元数据 |

### 为何采用快照代理而非重写 `BaseChannel`

早期方案曾考虑继承 LangGraph 的 `BaseChannel` 来拦截状态读写。实现中改为在 `@concurrent_node` 入口通过 `ContextVar` 向节点注入只读快照代理，原因在于乐观并发控制不仅需要知道节点写了什么，还必须精确知道节点在推理过程中读了哪些字段（包括读取不存在的键、遍历全部键集合等）。`BaseChannel` 只在超步结束时归约各分支的返回值，无法感知节点内部的读取依赖。采用节点代理后，LangGraph 图状态只负责编排流转与提交记录归约，共享业务状态则由 `StateStore` 单独维护事务边界，不修改 LangGraph 源码。

---

## 2. 状态模型、快照隔离与提交协议

### 2.1 状态类型与版本规则

为了保证内存后端和 SQLite 后端的行为一致，`models.py` 中的 `copy_value` 与 `copy_state` 在读写边界严格校验数据：键必须为 `str`，值限定为 `None`、`bool`、`int`、`float`（需满足 `math.isfinite`，拒绝 `NaN` 与 `Infinity`）、`list` 与 `dict`。数值检查统一采用 `type(v) in (int, float)`，防止 Python 中 `bool` 被当作整数参与数值运算。

共享状态在任一时点表示为不可变的 `Snapshot(state, versions, keyset_version)`。初始字段版本号为 `0`；每次成功提交后，被写入的顶层字段版本递增 `1`；若提交引入了原本不存在的顶层字段，该字段首次提交后版本为 `1`，同时 `keyset_version` 递增 `1`。嵌套对象以顶层字段为版本追踪单位。

### 2.2 读写追踪（`StateTracker`）

每次调用 `await coordinator.begin()` 会拿到当前状态快照的深拷贝，并创建本次尝试专用的 `StateTracker`：

- **读集记录**：`tx[key]`、`tx.get(key)` 和 `key in tx` 均返回快照值的深拷贝，同时记录观测到的版本号。读取缺失字段时，版本记为 `None`，从而与“字段存在但值为 `None`（版本号为非负整数）”明确区分。遍历（`__iter__`）或求长度（`__len__`）会置位 `_observed_keyset = True`，使后续新增字段能被检测到。
- **写集暂存**：`tx.set(key, value)` 暂存绝对替换（`SetValue`），`tx.add(key, delta)` 暂存相对基线的数值增量（`AddValue`）。同一顶层字段只保留本次尝试中的最后一次暂存；`add` 在登记时会即时校验基线值为数值且 `base + delta` 有限。读出的嵌套字典是隔离副本，修改后必须调用 `tx.set(...)` 才会进入写集。
- **单次提交限制**：提交时 `tracker._seal(owner)` 会校验协调器归属并关闭句柄。任何修补轮次都必须重新 `begin()` 获取新快照，不允许复用旧 tracker。

### 2.3 提交校验与并发时序（`CommitCoordinator`）

`CommitCoordinator._apply(tracker, current)` 在存储写锁内同步执行，仅包含纯内存计算，耗时通常在毫秒级：

1. **盲写与读集一并检查**：将写集涉及的字段与 `read_set` 合并为 `observed_versions`，因此未先读取直接写入的盲写同样受基线版本校验。
2. **拦截写集外过期读**：计算 `stale_reads = tuple(sorted(stale - writes.keys()))`。只要 `stale_reads` 非空或 `keyset_changed` 为真，说明节点决策所依赖的外部前提已经失效，协调器直接返回 `version` 冲突而不调用合并器，并将 `stale_reads` 附在 `Conflict` 中供下游修补优先重读。
3. **写集内冲突尝试合并**：当仅写集内字段版本落后且字段集合未变时，构造 `MergeRequest` 调用同步 `merger`。合并器返回的补丁必须保持与原写集完全一致的字段集合；返回 `None` 则产出 `version` 冲突。
4. **全候选约束校验**：无论是直接提交（`committed`）还是合并提交（`merged`），都会将补丁覆盖到最新快照生成完整候选状态，依次运行全部同步 `constraints`。任一约束返回非空错误字符串，整笔提交即原子回绝并返回 `constraint` 冲突，共享状态与版本保持不变。
5. **原子更新与指标**：空写集（只读提交）校验通过后返回 `committed` 且不改写存储；非空写集则原子发布新状态并递增对应字段版本。

两个并发节点共享同一状态时的典型交互如下：

```mermaid
sequenceDiagram
    participant A as 节点 A
    participant B as 节点 B
    participant C as CommitCoordinator
    participant S as SQLiteStore (WAL)

    par 锁外并行推理
        A->>S: begin() 读快照 (v=0)
        B->>S: begin() 读快照 (v=0)
        Note over A,B: 各自查询工具、调用大模型，暂存修改
    end
    A->>C: commit(tx_A)
    C->>S: BEGIN IMMEDIATE 核对版本 (v=0 == 0) + 约束
    S-->>A: committed (v=1)
    B->>C: commit(tx_B)
    C->>S: BEGIN IMMEDIATE 发现过期 (v=0 < 1)
    alt 可自动合并且满足约束
        C->>S: 执行 Merger + 约束校验
        S-->>B: merged (v=2, 零模型调用)
    else 无法合并或违反约束
        S-->>B: conflict (携带最新差异)
        Note over B: 过滤过期工具，保留有效缓存，局部修补后重新提交
        B->>C: commit(tx_B_repaired)
        C->>S: BEGIN IMMEDIATE 校验通过
        S-->>B: committed (v=2)
    end
```

```python
from agentos import CommitCoordinator, MemoryStore, QuotaMerger, nonnegative, at_most

store = MemoryStore({"budget": 100})
coordinator = CommitCoordinator(
    store,
    merger=QuotaMerger(),
    constraints=[nonnegative("budget"), at_most("budget", 100)],
)

tx = await coordinator.begin()
if tx["budget"] >= 20:
    tx.add("budget", -20)
result = await coordinator.commit(tx)  # result.status in {"committed", "merged", "conflict"}
```

`coordinator.metrics()` 返回不可变的 `CommitMetrics(committed, merged, version_conflicts, constraint_conflicts)`，附带 `conflicts` 与 `attempts` 派生属性。计数按实际定局的业务提交累计：一次节点首次提交遇版本冲突、修补后提交成功，会分别计入 1 次 `version_conflicts` 和 1 次 `committed`。已持久化凭据的幂等重放、发布回滚以及锁外校验触发的内部重查不会重复计数。

---

## 3. 存储后端与 SQLite 租约机制

`StateStore` 协议由 `snapshot()` 和 `update(transform)` 两个异步方法组成，内置两种实现：

- **`MemoryStore`**：通过单个 `asyncio.Lock` 保护快照，适用于同一事件循环内的轻量并发场景。
- **`SQLiteStore`**：面向文件型 SQLite 数据库。`SQLiteStore.open(path, scope, initial_state)` 启动时强制开启 `PRAGMA journal_mode=WAL`（未成功进入 WAL 模式直接报错），并以 `isolation_level=None` 手动管理 `BEGIN IMMEDIATE` 写事务。同一数据库文件与 `scope` 对应同一份共享状态，重开数据库会自动恢复已提交状态，`initial_state` 仅在首次建表时经 `INSERT OR IGNORE` 写入。

为了在崩溃重放与外部交付下保持一致性，`SQLiteStore` 在同一数据库中维护五张表，并在 `commit_operation` 内通过**同一条 `BEGIN IMMEDIATE` 事务**原子更新：

| 表名 | 主键 / 唯一键 | 用途 |
| --- | --- | --- |
| `agentos_state` | `(scope)` | 当前共享状态、字段版本号与 `keyset_version` 的 JSON 载荷 |
| `agentos_receipts` | `(scope, node, operation_id)` | 已提交操作的业务目标 SHA-256 指纹与最终 `graph_update` 凭据 |
| `agentos_records` | `(scope, collection, record_key)` | 与提交原子落盘的本地追加/业务记录（`RecordWrite`） |
| `agentos_leases` | `(scope)` | 串行兜底期间的独占租约令牌 `token` 与墙钟过期时间戳 `expires` |
| `agentos_outbox` | `sequence` / `(scope, effect_id)` | 待后台顺序交付的文件导出与 HTTP 请求队列，附 `(scope, kind, target, sequence)` 索引 |

### 租约等待与防死锁设计

串行兜底通过 `async with store.exclusive(seconds)` 申请短期独占租约，普通提交与租约申请共用 `_write(lease, wait_seconds)` 准入逻辑。如果在 `BEGIN IMMEDIATE` 写事务里直接休眠等待，会反向阻塞租约持有者删除租约所需的写锁。因此 `SQLiteStore` 采用“检查—退锁—只读等待—重查”的流程：

1. 首次进入 `BEGIN IMMEDIATE` 检查 `agentos_leases` 中是否存在未过期租约。若无冲突，直接在同一写事务内提交或抢占租约。
2. 若发现其他持有者，立即退出写事务释放 SQLite 写锁，换用独立的只读 WAL 连接等待释放。
3. 进程内通过 `WeakValueDictionary` 按 `(loop, path, scope)` 共享 `asyncio.Event`，持有者删除租约并提交后立刻唤醒同事件循环的等待者；跨进程释放或租约自然到期则由只读轮询发现，退避间隔按 `2 → 4 → 8 → 16 → 25 ms` 递增，受本地单调时钟等待预算（`loop.time()`，普通提交默认 `timeout + 15` 秒，独占申请用 `seconds`）与租约剩余墙钟时长共同约束。
4. 唤醒后仍须重新进入 `BEGIN IMMEDIATE` 核验租约，避免并发等待者同时写入；带租约的 `commit_operation` 在写完凭据准备 `COMMIT` 前还会再次确认租约未过期且未被替换。

此外，因为 `aiosqlite` 在后台线程执行 SQLite `COMMIT`，若外层协程在提交返回前被取消，容易出现底层已落盘而调用方丢失结果的撕裂。`recovery.py` 中的 `_finish_commit` 使用 `asyncio.shield` 等待持久化任务完成后再重新抛出 `CancelledError`。

---

## 4. 确定性合并器与业务约束

确定性合并器运行在提交临界区内，负责在零大模型开销、毫秒级耗时下化解版本落后但语义兼容的修改。三类内置合并器均实现同步接口 `Callable[[MergeRequest], State | None]`：能够安全合并时返回与原写集键一致的绝对值补丁，否则保守返回 `None` 交由局部修补。

| 合并器 | 适用字段 | 可自动合并的条件 | 保守拒绝（返回 `None`）的情况 |
| --- | --- | --- | --- |
| `QuotaMerger` | 一个或多个顶层数值配额字段 | 整个写集非空且全部为 `AddValue`，各字段在最新快照上按 $S'[k] = S_{\text{cur}}[k] + \delta_k$ 计算结果均为有限数值 | 写集混入任意 `SetValue`（即便该字段未过期）；字段缺失、当前值非数值（含 `bool`）或浮点溢出 |
| `DictPathMerger` | 单个顶层 JSON 字典字段 | 双方修改了互不重叠的子路径，或对同一路径做出了等价修改（底层复用 `tools.merge_json`） | 同一路径替换成不同值；删除与修改竞争；基线/当前/提案任一非字典；数组内容不同（数组整体比较） |
| `PythonASTMerger` | 单个顶层 Python 源码字符串 | 双方修改了不同的已有顶层函数、异步函数或类，且模块语句顺序与全树接口签名均未变化 | 同一顶层定义冲突或同一类内不同方法并发改动；定义增删重排、模块语句变化；任何函数/类接口签名变化；重名定义或语法错误 |

### 各类合并器的安全边界

- **`QuotaMerger`**：写集全为 `AddValue` 并不自动证明业务独立。固定订单扣减或固定金额转账在余额满足约束时可以安全重放；但如果调用方用 `tx.add("budget", target - tx["budget"])` 来表达“将余额设为 `target`”，在最新状态上重放增量会改变原意，此类赋值语义应使用 `tx.set`。同理，按旧余额比例算出的金额或依赖最新库存重新选仓的决策，需交由业务约束拦截后局部修补。涉及金额建议使用整数最小货币单位，避免浮点舍入误差。
- **`DictPathMerger`**：等价判断严格区分运行时类型（`bool`、`int`、`float` 互不等价），并严格区分键缺失与键值为 `None`。数组故意作为整体比较，因为在没有稳定对象主键的前提下，基于文本或序列 diff 对齐数组无法定义重复元素身份与重排竞争的语义。路径不重叠也不代表跨路径业务合法（例如 `low <= high`），跨路径关系仍须由约束表达。
- **`PythonASTMerger`**：`merge_python_ast` 对三份源码均执行 `ast.parse` 与 `compile(..., "exec")` 检查，并递归收集全树所有 `FunctionDef`、`AsyncFunctionDef`、`ClassDef` 的名称、装饰器、参数列表、返回注解、继承基类与类型参数。这一接口检查故意比“只查直接调用者”更保守，以免遗漏别名引用或动态调用。需要注意，`ast.unparse` 会重新规范排版并丢弃注释，且语法通过不能证明运行时行为正确；需要项目测试验收时，应配合 `RecoveryPolicy(validate=python_validator(...))` 在锁外运行回归测试。工具层另保留了基于行级非重叠 diff 的 `merge_python` 文本合并函数。

### 业务约束谓词

内置 `nonnegative(*fields)` 与 `at_most(field, maximum)` 会拒绝缺失字段、布尔值、字符串以及 `NaN` / `Infinity`。多字段约束可直接编写同步纯函数，通过返回 `None`，失败返回简短原因（供局部修补提示使用）：

```python
def allocation_limit(state):
    if state["flight"] + state["hotel"] > state["total"]:
        return "机票和酒店总支出超过预算"
    return None
```

约束运行在提交临界区内，须保持快速且无副作用，不发起网络请求、模型调用或外部子进程。

---

## 5. 局部增量修补与恢复策略

轻量节点可直接为 `@concurrent_node` 传入 `on_conflict` 回调自行处理冲突；需要跨崩溃幂等去重、上下文过滤、工具暂存与独占租约兜底时，配合 `SQLiteStore` 使用 `RecoveryPolicy`。

### 5.1 幂等凭据去重

`RecoveryPolicy.identify(state)` 为节点提取 `Intent(operation_id, goal)`，运行时据此生成 `OperationKey(node, operation_id, sha256(goal))`。节点执行前首先查询 `agentos_receipts`：若该 `(scope, node, operation_id)` 已存在凭据且目标指纹一致，直接解码并返回历史 `graph_update`（支持 LangChain 消息反序列化），确保重试与故障恢复不会重复扣减或重发副作用；若同一 `operation_id` 携带不同的 `goal` 指纹，则抛出 `ValueError` 拒绝覆写。

### 5.2 工具缓存复验与历史消息裁剪

冲突发生后，`IncrementalRepairer` 最多执行 2 轮局部修补（每轮受 `repair_timeout` 约束，默认 15 秒，覆盖 `repair` 与 `apply`，不含校验与提交耗时）。为防止大模型继续引用已经过期的工具输出，每轮修补在获取新快照后按以下规则构造 `RepairRequest`：

1. **刷新相关字段**：收集原读集、写集及冲突变更涉及的全部字段，从新快照读取最新值组成 `RepairRequest.current`。
2. **复验只读工具缓存**：遍历原始尝试经 `ToolStagingProxy` 记录的 `CachedRead(value, versions)`。仅当工具声明了具体依赖字段（非易变）且这些字段在最新快照上的版本（含缺失键 `None`）均未变化时，才将其结果保留在 `tool_results` 中，并将对应 `call_id` 计入有效集合。
3. **裁剪过期工具轮次（`_verified_prefix`）**：顺序扫描通过 `attempt.remember(messages, proposal)` 保存的历史消息。一旦遇到包含任意过期、未追踪或重复 `call_id` 的工具调用轮次，或遇到缺失、失败、未配对的 `ToolMessage`，消息序列立即在该轮次之前截断，只向大模型保留此前完整可信的对话前缀。

`repair(request)` 接收原始 `goal`、裁剪后的消息、原提案、结构化 `conflict`（含 `stale_reads`、`changes`、`keyset_changed`）、最新状态与有效工具缓存，返回 `RepairAnswer(plan, input_tokens, output_tokens, cached_tokens, failure, retryable)`。若返回 `plan=None` 或 `retryable=False`，恢复立即带着明确原因终止；若 `apply(attempt, plan)` 抛出 `ProposalRejected` 或单轮超时，失败原因将传给下一轮修补。

### 5.3 锁外异步校验与串行租约兜底

对于运行测试套件等耗时检查，`RecoveryPolicy.validate` 提供锁外异步校验钩子（典型实现为 `python_validator`，将候选文件写入受信项目副本的临时目录后执行固定命令，超时强制终止子进程）。提交流程最多执行 2 次“锁外校验 + 锁内复核”：先在锁外对预览候选跑完 `validate`，再进入 SQLite `BEGIN IMMEDIATE` 核对 `approved.versions == before.versions` 与 `keyset_version` 未变后落盘；若校验期间发生并发写入，则触发一次内部重查。

2 轮局部修补结束后，若仍停留在 **`version` 冲突**，运行时会申请最长不超过 15 秒的 `store.exclusive(policy.lease_seconds)` 独占租约，在持锁期间复查凭据并串行重跑提交一次。**`constraint` 冲突不会进入串行兜底**，因为资源不足或规则违背无法通过排队解决，直接返回明确失败记录。

---

## 6. 工具暂存与外部交付

为避免冲突分支在回滚前污染外部文件或远端服务，langgraph-tx 将外部写操作拆分为“事务内暂存、事务外顺序交付”两个阶段。

### 6.1 `ToolStagingProxy`

将 `ToolStagingProxy(registrations)` 传入 LangGraph `ToolNode` 的 `awrap_tool_call` 参数，所有工具均须显式注册并带有非空 `call_id`：

- **`ReadTool(dependencies=...)`**：支持三种声明——`ReadTool(())` 表示不可变数据（如商品目录，修补期始终复用）；`ReadTool(("stock",))` 表示依赖指定状态字段的版本（版本未变则复用，否则作废）；默认 `ReadTool(None)` 表示易变读取，不跨轮缓存。成功返回 `ToolMessage` 时优先缓存 `artifact`，其次缓存 `content`。
- **`WriteTool(stage)`**：推理期间不触发真实副作用，仅校验参数并经 `attempt.stage(call_id, stage(args))` 登记延迟构造函数 `EffectBuilder`，向模型返回 `{"status": "staged"}`。待协调器批准提交时，才在 SQLite 事务内以 `(before, after)` 两个快照构造最终的 `RecordWrite` 或 `PendingDelivery`。

### 6.2 `DeliveryWorker` 顺序与幂等交付

`RecordWrite` 随提交原子写入 `agentos_records`，可通过 `SQLiteStore.record(collection, key)` 即时查询；`PendingDelivery` 随同一事务写入 `agentos_outbox`，节点记录标注 `delivery="pending"` 与 `effect_ids`，由独立协程或进程调用 `DeliveryWorker.drain_once()` 消费：

- **同目标顺序出队**：`_claim` 通过 SQL 检查确保同一 `(scope, kind, target)` 下，只要存在序号更早且处于 `pending`、`running` 或 `needs_review` 的任务，后续任务不会提前执行，防止旧版本覆盖新版本。单次认领租约 30 秒，最多尝试 3 次，失败退避 $2^{\text{attempts}}$ 秒。
- **原子文件导出**：`file_export(field, target)` 捕获协调器批准的内容与准确修订号 `revision`，写入目标与内容哈希路径 `<sha256(target)[:16]>/<revision>-<sha256(content)[:16]>.py`，经临时文件 `flush` + `os.fsync` + `os.replace` 原子替换（POSIX 下补做父目录 `fsync`），并在 Windows 路径超过 240 字符时自动补加 `\\?\` 前缀兼容 `MAX_PATH`。工作区文件缺失时，`resolve_file(field, target)` 可从已交付记录中自动恢复。
- **幂等 HTTP 投递**：`HTTPService` 仅允许固定 HTTPS 端点或回环地址 HTTP 端点，禁用重定向，单次超时 ≤ 5 秒。投递前以 `sha256([namespace, scope, effect_id])` 生成确定性 `Idempotency-Key`，先 `GET <endpoint>/<key>` 查询状态，仅当远端返回 `missing` 且处于重试预算与幂等窗口内（留 5 秒余量）才发起 `POST`。远端返回 `rejected` 时调用可选 `HTTPDestination.release` 释放预留并标为 `failed`；网络超时等结果不明的情况转入 `needs_review` 暂停该目标队列，人工核对后经 `confirm_http(effect_id, accepted=...)` 结案。

---

## 7. LangGraph 接入与一致性边界

在 `StateGraph` 中启用 `RecoveryPolicy` 时，图状态的 `commits` 字段建议使用 `Annotated[list[dict], merge_commit_records]`（按 `(node, operation_id)` 去重归约）；未启用 `RecoveryPolicy` 的轻量节点可直接用 `operator.add`。若提交后的图更新需要引用合并后的最新共享状态，可配置同步函数 `RecoveryPolicy.project(update, approved)`；图更新含消息列表时应配合 LangChain `BaseMessage` 与 `add_messages`。完整的恢复与工具暂存接入可参考 `benchmarks/retail.py` 与 `benchmarks/python_replay.py`。

### 一致性与运行边界

| 维度 | 当前保证 | 明确不包含 / 使用前提 |
| --- | --- | --- |
| 事务原子边界 | 共享业务状态、字段版本、操作凭据、本地 `RecordWrite` 与 `agentos_outbox` 在同一 SQLite 事务内原子提交 | LangGraph 自身的 checkpoint 独立存储；外部 HTTP 最终结果以提供方状态与 `DeliveryWorker` 确认状态为准 |
| 并发部署范围 | 单机多协程及同机多进程共享同一 SQLite WAL 文件，由 `BEGIN IMMEDIATE` 串行化毫秒级提交 | 不提供跨主机分布式共识或分布式事务；若自定义工具也需直接写同一 SQLite 库，须显式并入同一事务 |
| 自动合并边界 | 写集外过期读、键集合变化、类型不符、Python 接口变动均保守拒绝，不静默丢写 | `QuotaMerger` 无法识别“以增量编码赋值”的语义；`PythonASTMerger` 不保留注释，语法编译通过不等价于行为正确 |
| 校验执行安全 | `python_validator` 在临时目录与超时限制下运行固定命令 | 回归测试会实际执行候选代码，处理非受信来源代码时应部署在容器或沙箱中 |
| 适用延迟区间 | 在数百毫秒至分钟级推理延迟下显著优于 2PL 与 Naive-OCC | 若节点纯本地计算仅需数毫秒，乐观控制与 SQLite 调度开销会成为主要耗时，此时直接加锁更简单 |
