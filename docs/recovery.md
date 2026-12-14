# 在 LangGraph 节点中启用局部恢复

给使用 `SQLiteStore` 的节点配置 `RecoveryPolicy`，即可在提交冲突后复用工具结果、修补提案，再把最终方案与工具写入一起提交。完整示例包含两个 Agent 争用同一仓库的库存。 [订单集成测试](../tests/test_recovery.py)

## 连接节点和工具

1. 让 `RecoveryPolicy.identify(state)` 返回 `Intent(operation_id, goal)`。用订单号或任务 ID 作为稳定的操作 ID，把数量、替代规则等不可变要求写入 `goal`。同一节点在同一 scope 下重放时使用同一个 ID。
2. 用 `@concurrent_node(coordinator, recovery=policy)` 包装异步节点。节点通过 `current_attempt().tracker` 记录读写，通过 `attempt.remember(messages, proposal)` 保留公开消息和原提案。图状态的 `commits` 字段使用 `Annotated[list[dict], merge_commit_records]`。如果提交图更新包含消息，用 LangGraph 的 `add_messages` 和稳定消息 ID。
3. 在这个节点内调用 `ToolNode(..., awrap_tool_call=ToolStagingProxy(registrations))`。用 `ReadTool(())` 声明不可变数据，用 `ReadTool(("stock",))` 声明依赖字段版本的结果。默认的 `ReadTool()` 只在当前尝试中提供结果，修补代码按需重新查询。写工具在 `WriteTool(stage)` 里自行校验参数并生成待写操作，也可直接调用 `attempt.stage(call_id, build)`。

`repair(request)` 返回 `RepairAnswer(plan)`，其中提案是 JSON 值。用 `RepairAnswer(None)` 表示业务无解，用 `ProposalRejected` 拒绝可修正的提案。若重试预算已经耗尽，用 `RepairAnswer(None, failure="原因", retryable=False)` 结束恢复并保留失败原因。异步 `apply(attempt, plan)` 校验业务目标，登记这轮读写和待写操作，并返回修补后的图更新。

`repair_timeout` 默认 15 秒，覆盖单轮的 `repair` 和 `apply`，最多两轮。候选校验和提交耗时另计。仍有版本竞争时，运行时可以申请独占租约整轮重跑一次。租约获取有独立的等待预算，获取后最长持有 15 秒。模型评测还为整次恢复设置共享请求预算，零售每笔订单 30 秒，Python 每个案例 120 秒。限流等瞬时错误优先按服务端 `Retry-After` 等待，否则使用短退避。等待计入剩余时间，超出时限就结束重试。已发出的请求可能缺少服务端用量，报告里的 `model_usage_unknown` 记录这类请求数，`tokens` 为已知用量之和。

修补只复用依赖仍有效、记录完整的工具消息。遇到过期或未追踪的工具输出时，传给修补器的消息从该工具轮次起截断，避免后续总结继续引用旧事实。

`request.conflict.stale_reads` 提供本次冲突中写集外的过期读字段。修补策略可据此优先刷新输入，并继续检查 `changes` 和 `keyset_changed`。提交尝试的汇总口径与 SQLite 租约等待机制见 [A 模块实现与对接](concurrency.md)。

## 读取提交和交付结果

待写处理器接收提交前的快照和协调器批准的快照。用 `RecordWrite(collection, key, value)` 写入本地追加记录，用 `SQLiteStore.record(collection, key)` 查询。状态、版本、本地记录、提交凭据和待投递任务共享 SQLite 事务。业务图更新使用 JSON 数据或 LangChain 消息。

图更新需要引用合并后的值时，配置同步函数 `RecoveryPolicy.project(update, approved)`，直接从最终快照生成图字段。

- **JSON**。用 `apply_json_changes` 处理对象路径上的 set 和 remove，将 `merge_json` 注册到项目的协调器合并函数。数组按整体值比较。
- **Python**。用 `python_validator` 在临时工作区校验协调器选定的候选版本。传入受信项目目录和固定的回归命令。提交时核对校验所用快照的版本，并写入通过测试的候选。通过 `file_export` 暂存导出，调用 `DeliveryWorker.resolve_file(field, target)` 读取已发布的当前版本。
- **HTTP**。用 `PendingDelivery("http", target, payload)` 暂存请求。为 worker 注册目标和幂等窗口，固定 `HTTPService` 的 URL。服务以相同的幂等键识别重放，返回 `missing`、`pending`、`succeeded` 或 `rejected`。`HTTPDestination.release` 用稳定业务操作 ID 释放被明确拒绝的预留。需要人工核对时，用 `confirm_http` 登记已确认的结果。

在独立的事件循环或进程中调用 `DeliveryWorker.drain_once()`。节点提交记录的 `effect_ids` 可传给 `worker.status(effect_id)` 查询交付结果。节点记录的 `delivery=pending` 表示 SQLite 已持久化投递任务。HTTP 成功以提供方确认和 worker 状态为准。

## 运行复现

从仓库根目录运行。先安装 `.[dev]`，再下载公开数据。

```powershell
python -m pytest -q
python -m benchmarks.contention --output data/contention-results.json
python -m benchmarks.retail data/online-retail-ii.zip --output data/retail-results.json
python -m benchmarks.python_replay data/git_good_bench.csv --cache data/replay-cache --output data/python-results.json
```

公开数据集与重放缓存统一放在 `data/` 目录，该目录已加入 `.gitignore`，不会被推送到 GitHub。

竞争微基准无需外部数据，用确定性模拟 Agent 测定纯系统开销。$N \in \{2,4,8,16\}$ 个 Agent 并发扣减共享配额槽，`--hotspot` 控制热点槽冲突率，`--delay` 模拟推理时延。五个对照方案共享同一份种子负载：`native`（无版本保护的共享字典读写，最后写入覆盖）、`two_pl`（悲观锁串行化整个读、推理与提交）、`full_rerun`（朴素乐观重跑）、`merge_only`（仅确定性合并消融，无修补）和 `local_repair`（完整系统）。

零售脚本从真实订单生成竞争窗口，配置 `DEEPSEEK_API_KEY` 后运行全模型配对实验。`--suite main` 比较默认通道、Reducer、2PL、整轮重跑和局部修补，`--suite ablation` 运行合并器 × 恢复策略的正交消融。每个窗口和并发度只生成一批共享初始模型提案，所有并发方案重放同一批提案，初始成本计入各组，恢复阶段再追加模型调用。原生 Reducer 在归约后校验业务约束，非法候选整窗拒绝且不修补；各组单次模型输出上限统一为 8000 Token；`full_rerun` 重新查询商品目录并生成分配，`local_repair` 复用有效目录信息并修订原分配。`--seed` 同时固定无放回窗口抽样和窗口内方案随机顺序，种子与抽样清单一并写入结果。默认模型为 `deepseek-flash`，可通过 `AGENTOS_MODEL_BASE_URL` 和 `AGENTOS_MODEL_ID` 配置兼容的 Chat Completions 服务。

代码脚本重放公开 Git 冲突，配置 `DEEPSEEK_API_KEY` 后按 `--suite` 执行模型实验。每组最多 3 次模型请求，每次最多 8,192 输出 Token。局部方案按冲突块分批，截断时视剩余请求预算拆批，所有块拼齐后才校验和发布。2PL 先尝试整文件模型合并，遇到 `model_output_truncated` 时也回退到冲突块分批修复；仍失败则保留明确错误。结果记录模型调用、截断、耗时、发布版本和与历史解法的 AST 匹配。默认重放校验 Python 语法。 [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [GitGoodBench Lite](https://huggingface.co/datasets/JetBrains/git_good_bench)

需要项目级回归时，追加 `--pytest-project "案例ID=本地项目目录"`，可按案例重复提供。为同一案例提供与历史合并版本对应的受信检出，并预先准备好该项目的测试依赖。两组都在检出的临时副本中替换目标文件，运行 `python -m pytest -q`，每次测试限时 60 秒。报告区分语法校验和 `pytest` 验收。项目测试会执行候选代码，应在适用于该代码的隔离环境中运行。
