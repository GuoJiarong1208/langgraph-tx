# 实验设计与图表说明

本文档描述评测的数据来源、对照方法、指标定义、复现命令与图表方案。所有原始结果 JSON 位于 `data/`（已 `.gitignore` 隔离，不上传）。评测代码在 `benchmarks/`：`contention.py`（场景①）、`retail.py`（场景②）、`python_replay.py`（场景③）、`model.py`（共享模型调用层）。

## 1. 实验环境

- Python 3.14，`langgraph==1.2.22`（按设计固定），Windows 单机 asyncio 事件循环
- 共享状态后端：SQLite WAL（`SQLiteStore`）；无恢复需求的对照组使用同一后端保证公平
- 模型实验：DeepSeek V4.1 Flash 兼容端点（Chat Completions），`temperature=0`，输出 JSON 模式；中继站统计 `cached_tokens`（前缀缓存命中）
- 同步屏障保证各分支基于同一版本提案后再提交，消除启动顺序噪声

## 2. 对照方法及其文献依据

| 对照组 | 方法学身份 | 文献来源 |
| --- | --- | --- |
| `native`（旧名） | 无并发控制的普通共享字典读写，强制旧快照覆盖；实际是 `unprotected_lww` 故障注入，不代表原生 LangGraph 通道 | 本系统的故障注入对照 |
| `langgraph_last_value` | 未修改的 LangGraph 默认通道：同超步写同一普通字段，记录真实 `InvalidUpdateError` | 直接运行 `langgraph==1.2.22` |
| `langgraph_reducer` | 原生 LangGraph Reducer + 原生图节点业务校验：库存字段使用 `Annotated[int, operator.add]`，候选非法时整轮拒绝并恢复初始库存，不修补 | 直接运行 `langgraph==1.2.22` |
| `two_pl` | 严格两阶段锁：读、推理、提交全程持锁 | Eswaran et al., SIGMOD 1976；Bernstein & Goodman, ACM Computing Surveys 1981 |
| `naive_occ`（零售中称 `full_rerun`） | 朴素乐观并发控制：版本校验失败即整节点回滚重跑，推理与工具查询全部重做 | Kung & Robinson, ACM TODS 1981 |
| `merge_only` | 消融组：仅确定性合并器（QuotaMerger），无修补通道 | 本系统消融；思想邻近 CRDT（Shapiro et al. 2011） |
| `local_repair` | 本系统完整版：版本追踪 + 确定性合并 + 保留上下文局部修补 | 本文方法 |

`langgraph_last_value` 和 `langgraph_reducer` 直接运行真实安装包，不创建 AgentOS 的 SQLiteStore、协调器或恢复器。其余对照组是**协议的忠实模拟**（单进程 asyncio），报告措辞应为“对比 2PL / OCC 协议”，不可声称对比 PostgreSQL 等工业实现；旧名 `native` 的结果不能表述为原生 LangGraph 结果。

## 3. 场景与负载

### 场景①：并发竞争微基准（合成负载，benchmarks/contention.py）

- **纯扣减负载**：N ∈ {2,4,8,16} 个 Agent 各从 10 个配额槽中扣减一个随机量。`--hotspot 0.6` 控制热点槽竞争率；热点槽容量设为热点需求的 60%（`--capacity-ratio`），保证约束型冲突必然出现。推理延迟 `--delay` 在 0.005s–2s 间取 6 个梯度。
- **分配决策负载（`--split`）**：每个 Agent 把需求量按"主槽优先、备槽补足"的规则拆分扣减——拆分比例由读取快照决定，冲突后必须**重算拆分**才能提交。用于制造"有业务逻辑可重算"的负载，区分合并与修补的贡献。
- 所有方案共享同一种子负载（`--seed 42`），每个 (方案, 规模, 延迟) 组合跑 5 次试验。

### 场景②：多角色库存规划（UCI Online Retail II 公开数据集）

- 数据源：https://archive.ics.uci.edu/dataset/502/online+retail+ii （结果 JSON 内记录 SHA-256 校验和）
- 从真实订单构造竞争窗口：同一天、同一 SKU 的多笔真实订单作为并发任务，库存容量 = 窗口内订单总需求。`main` 比较默认通道、Reducer、2PL、整轮重跑和局部修补五组；`ablation` 额外提供 `repair_only`、`merge_plus_rerun` 和 `merge_only`，形成合并器 × 恢复策略的正交消融。
- 默认规模为 20 窗口 × N∈{2,4,8} × 5 方案 = 300 次图执行。每个窗口和并发度先并发调用一次真实模型，形成共享初始提案，随后各并发方案重放同一批提案，保证初始工具信息、库存和模型答案一致；初始模型成本仍按固定成本计入各组，只有恢复阶段追加真实模型调用。各组单次模型输出上限统一为 8000 Token，避免把短上限造成的截断误判为协议失败。原生 Reducer 只做归约和约束校验，候选非法时整窗拒绝并恢复初始库存，不做局部修补。
- 随机化使用固定种子：先按最大 N 筛选合格总体，再以 `seed=42` 无放回随机抽取同一组窗口供所有规模和方案使用；每个窗口内用 `seed+1` 的独立随机序列打乱方案执行顺序。结果记录 `seed`、`sampled_windows`、方案列表和逐条原始结果，保证可复现并降低固定前 20 窗口及固定执行顺序的选择偏差。

### 场景③：协同代码冲突修复（GitGoodBench Lite 公开数据集）

- 数据源：https://huggingface.co/datasets/JetBrains/git_good_bench （900 行 = Java/Kotlin/Python 各 300；取 Python + merge 共 150 行）
- 筛选条件：恰有一个 `.py` 冲突文件（45 行结构性排除）、源文件 ≤ 2MB；从 GitHub 拉取基线、双父分支与人类历史合并提交（缓存于 `data/replay-cache/`，`GITHUB_TOKEN` 可解除匿名限流）
- **配对设计**：每个案例同时跑两个 arm——`local_repair`（只把冲突块 ±160 字符上下文发给模型，按块替换）与 `whole_file`（整文件合并再生）。同模型、同温度、同初始冲突，唯一变量是修补范围。
- 校验：候选版本经 `git merge-file --diff3` 构造、语法编译检查；`--pytest-project` 可对项目跑回归后才发布。

## 4. 指标定义

| 指标 | 定义 |
| --- | --- |
| 履约率 / 成功率 | 提交被接受且业务目标达成的任务数 / 总任务数 |
| 违例率 | 共享状态违反业务约束（如库存为负、总量不守恒）的试验数；仅统计有最终状态的试验，另列 `violation_checks` |
| 图执行错误 | 原生图以异常结束的试验数 `graph_errors`；没有最终状态时原始 `violations=null`，不与状态违例混算 |
| Makespan P50/P95 | 一次试验从启动到全部分支结束的总耗时中位数 / 95 分位 |
| 吞吐 | 履约任务数 / 总耗时（agents/s 或 orders/s） |
| 冲突 / 合并 / 恢复 | 分别记录版本或约束冲突、零 Token 自动合并 `merged`、实际局部修补轮次 `repair_attempts` 和串行兜底次数 `serial_fallbacks` |
| 恢复耗时 | 进入恢复到生成最终恢复记录的耗时 `recovery.duration_ms`；成功与失败恢复均保留并注明样本范围 |
| 多重比较 | 每个并发规模分组内对全部假设使用 Holm 校正，保留原始 `p_value`，以 `p_adjusted < 0.05` 判断显著性 |
| Token 与缓存 | 修补消耗的输入/输出 Token；`cached_tokens` 为前缀缓存命中 |
| AST 一致率 | 修复结果的语法树与人类历史合并提交一致的比例 |
| 发布一致性 | `DeliveryWorker` 发布到工作区的版本 == 协调器批准的版本 |

## 5. 结果摘要

### 5.1 场景①：延迟-耗时曲线（纯扣减负载，N=16，Makespan P50 ms）

| 推理延迟 | native | two_pl | naive_occ | merge_only | local_repair |
| --- | --- | --- | --- | --- | --- |
| 0.005s | 36.7 | 671.5 | 994.9 | 528.8 | **474.0** |
| 0.1s | 125.0 | 2206.4 | 1317.7 | 975.7 | **669.6** |
| 0.25s | 275.6 | 4573.8 | 1954.5 | 681.2 | **728.9** |
| 0.5s | 531.7 | 8739.0 | 3279.0 | 1093.9 | **1261.7** |
| 1s | 1033.7 | 16633.0 | 5549.3 | 1630.0 | **1687.8** |
| 2s | 2027.4 | 32762.2 | 10963.4 | 2523.4 | **2716.6** |

- two_pl 严格线性退化（= N×推理延迟），2s 时比 local_repair 慢 **12.1 倍**，吞吐锁死 0.35 agent/s 不随并发增长
- naive_occ 重试浪费的推理算力随延迟放大（1s 时 167 次重试 = 167s 无效推理）
- local_repair 相对裸并行的协调开销占比从 5ms 时的 12.9× 降到 2s 时的 **1.34×**
- native 所有试验 100% 出现状态违例（5/5）

### 5.2 场景①分配决策负载（split，N=16）与场景②零售（五方案，N=16）

| 方案 | split @5ms 履约 | split @0.5s 履约 | 零售履约 | 零售工具查询 |
| --- | --- | --- | --- | --- |
| native | 80/80（违例 5/5） | 80/80（违例 5/5） | 320/320（违例 20/20） | 320 |
| two_pl | 80/80 | 80/80（8.7s） | 320/320 | 320 |
| naive_occ | 76/80 | **27/80**（重试预算耗尽） | 320/320 | **883** |
| merge_only | 48/80 | 53/80 | 159/320 | 320 |
| local_repair | **79/80** | **80/80（1.2s）** | **313/320** | **320** |

- 分配决策负载证明修补通道的价值：merge_only 按旧快照拆分硬套新库存 → ~62% 履约；local_repair 重算拆分 → ~100%
- 历史零售模型对照（20 窗口 N=2）：local_repair 查询 40 vs full_rerun 70，Token 11,518 vs 13,384。该文件使用旧的“本地规则初始分配 + 三组模型臂”协议，不与新版全模型、随机抽样结果混算；应按新版命令重新生成后再用于答辩。

### 5.3 场景②历史机制探针：固定窗口原生通道

旧结果位于 `data/retail-langgraph-native-results.json`，记录真实包版本、`langgraph.graph` 模块路径、数据 SHA-256、每窗口初始/最终库存和原始异常；共 20 固定窗口 × 4 并发规模 × 2 方案 = 160 次图执行，未调用模型。该探针中的 Reducer 尚未加入业务约束校验，因此只用于解释机制，不作为当前公平模型对照的结果。

| 并发规模 | 默认通道：`InvalidUpdateError` | 默认通道履约 | Reducer：负库存窗口 | Reducer 履约 |
| --- | --- | --- | --- | --- |
| N=2 | 20/20 | 0/40 | 20/20 | 40/40 |
| N=4 | 20/20 | 0/80 | 20/20 | 80/80 |
| N=8 | 20/20 | 0/160 | 20/20 | 160/160 |
| N=16 | 20/20 | 0/320 | 20/20 | 320/320 |

- **默认通道**：两个库存字段不加 Reducer，节点返回按读取快照计算的完整新库存。同超步多写由真实 LangGraph 抛出 `InvalidUpdateError`，图执行失败。`violations=null`、`violation_checks=0` 表示没有成功最终状态可判，不能把 80 次异常写成“零违例”；应看 `graph_errors=80`。
- **Reducer**：`primary`、`backup` 使用 `Annotated[int, operator.add]`，节点返回旧快照分仓方案对应的扣减增量，订单方案列表也由原生列表 Reducer 收集。80/80 图执行完成且订单方案数量正确，但 80/80 最终主仓为负。独立复核的 80/80 库存守恒等式成立，因此这里的违例原因是负库存，不是丢失更新。
- 这个 Reducer 结果由当前“主仓库存=最大单笔订单、所有节点按旧快照主仓优先分配”的负载决定，不表示 `operator.add` 对所有数值任务都会出错。固定单账户扣减且总额不超库存时，增量 Reducer 可以正确完成。
- 默认通道快速报错与完整系统成功履约的耗时不属于同一种结果，不能只凭 Makespan 宣称性能优劣；必须同时列执行失败、履约和违例口径。

### 5.4 场景③：代码冲突配对对照（104 对案例，真实模型）

| 指标 | local_repair | whole_file | 倍数 |
| --- | --- | --- | --- |
| 解决率 | **85/104（81.7%）** | 43/104（41.3%） | 2.0× |
| AST 一致 | **45** | 24 | 1.9× |
| 输入 Token | **113,582** | 1,900,373 | 便宜 16.7× |
| 输出 Token | 611,922 | 676,472 | 便宜 1.1× |
| 中位恢复耗时 | **25.1s** | 32.6s | 快 23% |
| 配对胜负 | 仅我方赢 **43** | 仅对方赢 1 | 43:1 |
| 发布一致性 | **208/208（100%）** | — | — |

- 前缀缓存：local_repair 命中 16,640（14.7%），whole_file 命中 380,544（20.0%）——后者命中率高是长重复提示词的副产品，原始成本仍高一个数量级
- 失败案例集中在超大冲突块（输出顶满 8192 Token 截断），已在改进文档中给出分片修补方向

## 6. 图表方案（建议四图一表）

1. **图1 延迟-Makespan 曲线**（场景①纯扣减）：X 轴推理延迟（log，0.005–2s），Y 轴 Makespan P50（log），五方案五条线。数据源：`data/contention-results.json` + `contention-delay{01,025,05,1,2}.json` 的 `summary["{arm}/16"]["p50_ms"]`。**核心论点图**：two_pl 直线发散，local_repair 平缓。
2. **图2 履约率对比柱状图**（场景② + split 负载）：五方案分组柱，native 标注违例数。数据源：`data/retail-results.json`、`data/contention-split*.json` 的 `fulfilled/offered`。
3. **图3 冲突处理成本分解**（场景②，N=16）：local_repair / merge_only / full_rerun 的"自动合并 / 修补 / 重试查询"堆叠条。数据源：`merged`、`queries`、`hard_conflicts` 字段。
4. **图4 场景③配对散点/对比柱**：左轴解决率（81.7% vs 41.3%），右轴输入 Token（11.4 万 vs 190 万，log）。数据源：`data/python-results-batch{1,2,3}.json`。
5. **表1 综合对照表**：§4 全部指标 × 五方案（场景②数据为主表）。

## 7. 复现命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m benchmarks.contention --delay 0.5 --seed 42 --output data/contention-delay05.json
.\.venv\Scripts\python.exe -m benchmarks.contention --split --delay 0.5 --seed 42 --output data/contention-split-delay05.json
# 零售与代码实验必须配置 DEEPSEEK_API_KEY（或 AGENTOS_MODEL_BASE_URL/AGENTOS_MODEL_ID 兼容端点）
.\.venv\Scripts\python.exe -m benchmarks.retail data/online-retail-ii.zip --suite main --seed 42 --agents 2 4 8 --output data/retail-model-fair-results.json
.\.venv\Scripts\python.exe -m benchmarks.retail data/online-retail-ii.zip --suite ablation --seed 42 --agents 2 4 8 --output data/retail-model-ablation-results.json
.\.venv\Scripts\python.exe -m benchmarks.python_replay data/git_good_bench.csv --cache data/replay-cache --suite main --seed 42 --output data/python-native-results.json
```

旧 JSON 使用各自的 historical 参数和固定前若干窗口，不能与上述全模型、随机抽样协议混算。

## 8. 已知局限（报告须如实声明）

- 场景①为合成负载，用于控制变量测定机制开销，不代表真实工作负载分布
- 场景②竞争窗口由真实订单构造（同日同 SKU 订单模拟并发），非真实并发日志；原生 Reducer 的 80/80 负库存只适用于当前主仓优先负载，不能外推到所有 Reducer 应用
- 场景③模型调用经第三方中继站，偶发返回 null 或挂起；`retryable` 止损与重试机制已缓解，残余失败以 `failure` 字段如实记录
- two_pl 在毫秒级推理延迟下与 local_repair 相当甚至更优——本系统面向的是秒级推理的 LLM 场景
- 纯数值扣减负载下修补通道收益趋近于零且引入少量额外竞争（分配负载与零售场景下收益显著）
