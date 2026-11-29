# A 模块实现与对接

郭佳荣负责 `StateTracker`、`CommitCoordinator`、共享状态存储和 LangGraph 节点接入。其他成员可从 `agentos` 导入公开类型，从 [双分支示例](../src/agentos/demo.py) 开始联调。

## 共享状态与事务

1. `await coordinator.begin()` 取得同一时点的状态、字段版本和字段集合版本，返回本次尝试的 `StateTracker`。
2. 通过 `tx[key]`、`tx.get(key)`、成员检查等操作读取快照。读取缺失字段记录为版本 `None`，枚举或计数字段会记录对字段集合的依赖。嵌套字段以顶层字段为版本单位。
3. `tx.set(key, value)` 暂存绝对替换，`tx.add(key, delta)` 暂存数值增量。每个字段保留最后一次暂存操作，累计量应由调用方先合成再暂存。读操作始终返回基线快照，修改嵌套值后要调用 `set` 将它加入写集。状态值使用可序列化的 JSON 类型，数值须有限。
4. `await coordinator.commit(tx)` 校验读集和写集的基线版本。盲写也比较基线版本。字段集合变化或写集外读依赖过期时直接返回冲突。仅写集内字段过期时，可交给已配置的合并器判断。两条成功路径均校验最新候选状态的业务约束。
5. 提交成功后，已提交字段的版本各增加 1。初始字段版本为 0，新建字段首次提交后为 1。约束拒绝和冲突保留原状态与版本。每个 tracker 只能提交一次，修补时应重新 `begin()`。

### 直接使用

```python
from agentos import CommitCoordinator, MemoryStore, SQLiteStore


async def reserve_budget():
    store = MemoryStore({"budget": 100})
    coordinator = CommitCoordinator(store)
    tx = await coordinator.begin()
    if tx["budget"] >= 20:
        tx.add("budget", -20)
    return await coordinator.commit(tx)


async def open_persistent_budget():
    store = await SQLiteStore.open("agents.sqlite3", "run-001", {"budget": 100})
    return CommitCoordinator(store)
```

`MemoryStore` 适用于同一 asyncio 事件循环内共享一个 store 的任务。SQLite 通过 `BEGIN IMMEDIATE` 在读取待校验的最新状态前取得写事务。值、版本和字段集合版本放在同一条数据库记录里，经一次事务一起发布。相同数据库路径与 `scope` 对应同一份共享状态，重开数据库会恢复已提交状态，`initial_state` 只在 scope 第一次创建时使用。SQLite 对同一数据库文件里的写入进行排序。两种后端都在节点推理结束后才进入提交临界区。约束和合并器应快速执行，实验要实测耗时。

### SQLite 租约等待

普通提交与串行兜底的租约申请走同一准入逻辑。首次尝试在写事务中检查租约。发现已有持有者时，先退出写事务，再用独立连接只读查询。同一事件循环内，同一数据库路径和 `scope` 的持有者在删除租约并提交后唤醒等待者。其他进程释放和自然到期通过只读轮询发现，间隔取 2、4、8、16 毫秒，随后最多 25 毫秒，并受租约剩余时间和等待预算限制。

通知和轮询结果只触发重试。等待者仍在 `BEGIN IMMEDIATE` 中重新检查租约，避免两个等待者同时取得写权限。已过期或被替换的 token 会被拒绝，发布前再次验证 token。轮询使用事件循环的单调时钟计算本地等待预算，数据库保存墙钟到期时间，便于跨进程比较。普通提交的等待预算仍是 `timeout + 15` 秒，`exclusive(seconds)` 用 `seconds` 作为获取预算，成功取得后再开始计算持有期。SQLite 自身获取写锁仍受连接的 `timeout` 约束。 [SQLite 事务](https://www.sqlite.org/lang_transaction.html) · [asyncio 单调时钟](https://docs.python.org/3/library/asyncio-eventloop.html#asyncio.loop.time)

### 提交指标

`coordinator.metrics()` 返回不可变的 `CommitMetrics` 快照，包含 `committed`、`merged`、`version_conflicts` 和 `constraint_conflicts` 四个计数。`conflicts` 和 `attempts` 分别提供冲突合计与尝试总数。计数在当前协调器实例内累积，独立实验使用新实例，多进程汇总时由调用方汇总各实例。读取快照不会重置指标。

```python
from dataclasses import asdict

metrics = coordinator.metrics()
print(asdict(metrics), metrics.attempts)
```

指标按完成的提交尝试计数。一次任务的首次提交因版本冲突、修补后提交成功，会分别计入一次 `version_conflicts` 和一次 `committed`。成功的只读提交也计为一次 `committed`。重放已持久化的提交凭据、发布失败回滚和内部校验重查不会增加计数。`benchmarks/contention.py` 在每轮 JSON 的 `commit_metrics` 字段输出四个计数，原有 `conflicts`、`fulfilled` 与恢复耗时继续反映任务和方案的统计口径。

## LangGraph 接入

设计稿原先提出从 `BaseChannel` 捕获读操作。实现采用节点入口注入只读快照代理，因为并发控制需要观测节点使用了哪些字段。节点使用 `@concurrent_node(coordinator)` 和 `current_tracker()` 读写业务数据。LangGraph 图状态保存编排数据与提交记录，下游节点通过 `coordinator.snapshot()` 读取该 scope 的最新业务状态。

给图状态声明 `commits: Annotated[list[dict[str, Any]], operator.add]`，使并行节点的提交记录能在同一超步归约。装饰器允许用 `result_key` 为这组记录指定其他字段名。普通节点返回图状态更新字典或 `None`。只有提交成功才发布该节点返回的更新，提交结果始终进入记录。为每个独立实验运行使用新的存储 scope，并为同一 scope 的所有协调器使用一致的约束配置。初始化状态应满足业务约束。

## 成员对接

B 模块已有可直接注册的 `QuotaMerger`、`DictPathMerger`、`PythonASTMerger` 与数值约束，详见 [熊雅琪：合并器与业务约束](mergers.md)。

**熊雅琪（合并器与约束）**。将确定性合并函数传入 `CommitCoordinator(..., merger=merge)`。`MergeRequest` 提供 `base`、`current`、`read_set`、原始操作 `writes`、在基线上计算的 `proposed`，以及过期字段的 `changes`。`SetValue` 表示绝对替换，`AddValue` 表示相对于基线的增量。合并成功时返回与原写集字段一致的补丁，值是相对于最新状态解析后的绝对值。无法安全合并时返回 `None`。处理多字段提案时，合并器需要判断未变更字段上的提案是否仍依赖同一提案中已过期的字段。`constraints=[...]` 接收同步函数，每个函数检查整个候选状态，成立时返回 `None`，失败时返回简短原因。回调运行在提交临界区内，宜保持无副作用并避免网络、子进程和长时间测试。

**程心妍（局部修补与工具暂存）**。`on_conflict` 接收 `(conflict, coordinator, graph_update, tool_results)`，在提交临界区释放后执行。`Conflict` 包含类型、原因、变更字段的旧值和新值及对应版本，以及本次拟写值。`current_version is None` 表示字段缺失，可与值为 `None` 区分。约束型冲突的 `proposed` 是实际被拒绝的候选补丁。工具层可调用 `current_tracker().remember_tool_result(call_id, result)` 缓存一次只读调用的 JSON 结果，修补回调会收到该节点缓存的副本。回调可利用缓存和节点积累的消息生成新方案，再调用 `begin/commit` 并返回最终 `CommitResult`。如果修补改变了需要发布的图数据，可同步修改 `graph_update`。工具的暂存与最终发布需由工具模块接入。SQLite 的原子提交覆盖本库的业务状态和字段版本。若工具也要写 SQLite 并共享原子边界，需要由两边集成到同一个数据库事务中。

跨字段过期读现在会附带 `Conflict.stale_reads`，按字段名排序，内容为读过、已过期且不在写集里的字段。修补策略可优先重读这些字段。`changes` 仍包含完整版本差异，`keyset_changed` 表示字段集合依赖失效，后两者仍应参与判断缓存能否继续使用。读取升级前保存的提交凭据时，可用 `record["conflict"].get("stale_reads", [])` 兼容旧记录。

**崔可喻（评测）**。使用 `python -m agentos.demo` 验证确定性并发冲突。`CommitResult.status` 有 `committed`、`merged`、`conflict` 三种。`duration_ms` 测量一次 `commit` 的墙钟时间，包括存储等待和写入。节点记录附带 `node`，修补返回新结果时用 `initial_attempt` 保留首次冲突。修补总耗时、Token、全图吞吐量由评测端单独计量。测量不同策略时使用相同的初始业务状态和并发调度条件。

## 持久化与恢复边界

业务状态事务和 LangGraph checkpoint 分别保存。需要跨进程重放去重、修补租约或工具暂存时，给 SQLite 节点启用 `RecoveryPolicy`，用业务操作 ID 在同一个事务内保存提交凭据。旧版 `on_conflict` 回调适用于由调用方自行管理恢复和重复提交的节点。 [局部恢复接入](recovery.md)
