# AgentOS 多智能体并发状态管理与增量恢复：实验设计文档

本文档严格遵循实证软件工程的受控实验设计方法（Controlled Experiment Design：明确研究问题与可检验假设 → 随机抽样实验单元 → 平衡与正交的析因/配对设计 → 规范定义响应变量 → 描述性与推论性统计分析 → 四大效度威胁控制），用于指导 AgentOS 项目的正式评测、结果分析与答辩汇报。

所有评测脚本位于 `benchmarks/`：
- 共享统计模块：[stats.py](../benchmarks/stats.py)
- 场景① 共享配额竞争微基准：[contention.py](../benchmarks/contention.py)
- 场景② 多 Agent 零售双仓库存规划：[retail.py](../benchmarks/retail.py)
- 场景③ 多 Agent 协同代码冲突修复：[python_replay.py](../benchmarks/python_replay.py)
- 统一模型调用层：[model.py](../benchmarks/model.py)

---

## 1. 研究目标与研究问题（Research Questions）

多智能体协作的核心系统矛盾在于：**大模型推理窗口长（秒级至分钟级），而共享状态提交仅需毫秒级**。传统方案在“安全、并发速度、恢复成本”三者之间难以兼得。本实验围绕以下三个递进的研究问题（RQ）展开：

- **RQ1（安全性与可用性）**：在多 Agent 并发修改共享状态时，相比原生 LangGraph（默认通道与 Reducer），AgentOS 能否在不崩溃的前提下保证状态零违约，同时维持高任务完成率？
- **RQ2（并发性能与扩展性）**：在同样保证零违约的前提下，相比传统悲观锁串行方案（2PL），当并发 Agent 数量 $N$ 增大或推理延迟升高时，AgentOS 能否显著缩短总耗时？
- **RQ3（冲突恢复与组件正交消融）**：发生状态冲突时，相比清空上下文的整轮重跑（Naive-OCC / 整文件再生），AgentOS 的“确定性合并器 + 保留上下文与工具缓存的局部修补”能否独立且协同地提升完成率，并显著降低修补耗时、Token 消耗与重复工具查询？

---

## 2. 三个测试场景与定位分工

为兼顾**协议机制的精确控制变量**与**真实多 LLM Agent 的语义协作复杂度**，实验设置三个互补场景：

| 场景 | 脚本 | 是否调真实大模型 | 数据来源 | 核心实验定位 |
| --- | --- | --- | --- | --- |
| **场景①：共享配额竞争微基准** | `benchmarks/contention.py` | 否（以 `delay` 精确控制推理耗时） | 固定种子合成热点负载 | 排除网络波动，精准绘制“推理耗时（5ms–2s）vs 总耗时”的协议扩展曲线 |
| **场景②：零售双仓库存规划** | `benchmarks/retail.py` | **100% 真实大模型**（首轮+修补全真调） | UCI Online Retail II 公开数据集（真实订单、商品描述、单价） | **核心主实验**：验证多 LLM Agent 在工具查询 + 数值库存约束下的 5 水平对比与 2×2 正交消融 |
| **场景③：协同 Python 代码冲突修复** | `benchmarks/python_replay.py` | **100% 真实大模型** | GitGoodBench Lite 公开数据集（真实开源 Python 双父分支冲突） | 验证复杂结构化状态（源码 + 编译/回归测试约束）下，局部冲突块修补对比整文件再生与原生通道的收益 |

> **口径界限**：场景①仅用于评估底层并发协议开销与延迟敏感性，不作为“大模型语义修补能力”的证据；大模型层面的完成率、Token 节省与局部修补有效性，全部由 100% 调用真实大模型的场景②与场景③提供证据。

---

## 3. 实验单元与随机抽样（Experimental Units & Sampling）

为消除“手工挑数据”带来的**选择偏差（Selection Bias）**，实验对样本总体与抽样流程作严格规定：

1. **实验单元（Experimental Unit）定义**：
   - 场景①：1 次固定种子的随机竞争试验（`trial`），包含 $N$ 个并发配额扣减任务。
   - 场景②：1 个真实零售竞争窗口（`Window`），由 UCI Online Retail II 中**同一天、同一 SKU 的多笔真实订单**聚合而成（过滤退单与非数字订单号，同时读取真实商品描述 `Description` 与单价 `Price`）。初始库存设为 `primary = max(各订单量)`、`backup = 总需求 - primary`，使总库存恰等于总需求且首轮主仓优先策略必然产生竞争。
   - 场景③：1 个 GitGoodBench Lite 中的真实 Python 单文件三方合并冲突案例（含 `base / left / right / historical_merge` 四版本源码）。
2. **随机抽样（Simple Random Sampling without Replacement）**：
   - 场景②：先按最大并发度筛选出合格总体（如 `len(orders) >= 8` 的全年全部窗口），再以固定随机种子 `--seed 42` **无放回随机抽取 $n = 20$ 个窗口**，供所有并发规模与对比方案共享，彻底消除旧版截取前 20 个窗口导致的季节性选择偏差。
   - 场景③：从全部合格 Python 合并案例池中，以 `--seed 42` 随机打乱后无放回抽样 `--limit` 个案例。
3. **限定推断总体（Population Scope）**：
   - 实验结论严格限定于“存在共享状态写竞争的多 Agent 并发任务窗口”，不盲目外推至完全无冲突的独立并行任务。

---

## 4. 自变量、处理水平与实验设计（Factorial & Paired Design）

### 4.1 为什么采用“配对设计 + 首轮真 LLM 共享重放 + 真随机顺序”？

- **配对设计（Paired / Within-Unit Design）**：对**同一个随机抽出的实验单元**依次施加不同并发控制策略，计算同一单元上的配对差值 $D_i = Y_{\text{treatment}, i} - Y_{\text{control}, i}$。配对设计能将不同窗口在订单数量、商品提示词长度、代码复杂度上的个体差异噪声大幅抵消。
- **首轮真 LLM 共享重放（场景②）**：为避免云端大模型即便在 `temperature=0` 下的微小波动导致不同并发组面临不同的初始冲突，每个 `(window, size)` 单元先并发**真实调用一次大模型**生成首轮分仓提案，并记录这批请求的真实并发墙钟耗时（`initial_wall_ms`）与 Token 消耗；随后同窗内所有并发组（`langgraph_last_value` / `langgraph_reducer` / `full_rerun` / `repair_only` / `merge_plus_rerun` / `merge_only` / `local_repair`）共享同一份真实 LLM 首轮提案（并将真实首轮耗时与 Token 完整计入各组总指标），保证绝对公平的冲突起点；串行组 `two_pl` 因逐笔读取最新库存，全程现场独立调用真实大模型；所有冲突后的重跑与局部修补阶段均现场独立调用真实大模型。
- **顺序随机化（Randomization）**：在每个实验单元内部，使用独立随机种子（`seed + 1`）通过 `rng.shuffle` **真随机打乱各对比方案的执行顺序**，消除 API 时段抖动、服务端缓存预热与测量顺序偏差（History / Order Bias）。

---

### 4.2 实验 A（主实验）：$5 \times 3$ 平衡析因配对设计（回答 RQ1、RQ2）

- **因子 1：并发控制方法（5 个递进水平）**

  以零售场景中“主仓 4 件、备仓 1 件，订单 A（买 4 件）与订单 B（买 1 件）同时查工具并调大模型决策”为例，5 个水平构成从“无保护”到“AgentOS 完整版”的完整逻辑链：

  | 水平 | 代码标识 | 核心机制 | 面对冲突时的行为 | 设立目的 |
  | --- | --- | --- | --- | --- |
  | **水平 1** | `langgraph_last_value` | 原生 LangGraph 默认通道（`primary: int`） | 同超步多节点写入同一字段，框架直接抛出 `InvalidUpdateError` 中断 | 证明原生默认写法无法支持同字段并发写 |
  | **水平 2** | `langgraph_reducer` | 原生 LangGraph 归约通道（`Annotated[int, add]`） | 场景①/③直接产生负值/丢失更新违约；场景②额外接入事后 `validate` 校验节点，发现负库存时**整窗回滚拒绝**（0 违约但完成率归零） | 回应“原生 Reducer 能否直接解决”：不加校验则违约，加事后校验回滚则无法局部恢复、完成率崩塌 |
  | **水平 3** | `two_pl` | 严格两阶段悲观锁（`asyncio.Lock`） | 读状态、查工具、调大模型、提交全程持锁排队串行执行 | 传统安全下限：0 违约，但总耗时随并发规模 $N$ 线性膨胀 |
  | **水平 4** | `full_rerun`（场景③为 `whole_file`） | 朴素乐观重跑（Naive-OCC，无合并器） | 并发执行、提交验版本；冲突后**清空工具缓存与历史上下文**，重查工具并重新调用大模型从零生成 | 传统乐观并发基线：0 违约且快于 2PL，但冲突代价高（浪费查询、Token 与时间） |
  | **水平 5** | `local_repair` | **AgentOS 完整版（实验组）** | 并发执行、提交验版本；兼容增量由确定性合并器 **0 Token 自动合并**；硬冲突保留已验证历史消息与 `ToolStagingProxy` 只读工具缓存，仅注入冲突差异做单步局部修补（最多 2 轮，失败兜底 15s 独占租约串行） | 验证本系统能否同时实现 0 崩溃、0 违约、高完成率、低耗时与低成本 |

- **因子 2：并发规模 $N$（3 水平）**：`N ∈ {2, 4, 8}`（场景①与场景②为完整的 $5 \times 3$ 平衡析因设计；场景③受限于真实 Git 双父分支结构，固定 $N = 2$）。
- **额外控制因子（场景①）**：模拟推理延迟 `delay ∈ {0.005s, 0.1s, 0.25s, 0.5s, 1.0s, 2.0s}`。

---

### 4.3 实验 B（正交消融实验）：$2 \times 2$ 析因配对设计（回答 RQ3）

在主实验中，`local_repair` 相对 `full_rerun` 同时启用了“确定性合并器”和“保留上下文局部修补”两项技术。为严格满足实验设计的**正交性（Orthogonality）**——确保不同组件的效应可以独立估计、互不混淆——实验 B 构造如下 **$2 \times 2$ 正交析因表**（另附完全关闭恢复通道的 `merge_only` 作为无恢复边界参照）：

| | **因子 B = 0：冲突后清空重跑**（丢工具缓存与原方案） | **因子 B = 1：保留上下文局部修补**（复用缓存与历史消息） |
| --- | --- | --- |
| **因子 A = 0：关闭确定性合并器** | `full_rerun`（Naive-OCC） | `repair_only`（纯局部修补，无自动合并） |
| **因子 A = 1：开启确定性合并器** | `merge_plus_rerun`（场景③为 `whole_file`：先自动合并，硬冲突时清空重跑） | `local_repair`（**AgentOS 完整版**） |

> **正交收益拆解**：
> - **同列上下比**（`A=1` vs `A=0`）→ 独立估计**确定性合并器**的主效应；
> - **同行左右比**（`B=1` vs `B=0`）→ 独立估计**保留上下文局部修补 + 工具缓存**的主效应；
> - **对角比 + `merge_only`** → 验证二者协同效果及“只合并、不修补”时的完成率缺口。

---

## 5. 因变量定义（Response Variables）

所有因变量在三个场景与输出 JSON 中保持统一口径，分为**核心结果变量**与**过程机制变量（Intermediate Variables）**：

| 类别 | 因变量名称 | 对应 JSON 字段 | 操作性定义（Operational Definition） | 对应 RQ |
| --- | --- | --- | --- | --- |
| **结果：安全** | **图崩溃率** | `crash_rate` (`graph_errors / n`) | 执行期间抛出 `InvalidUpdateError` 等图级异常而中断的窗口占比 | RQ1 |
| **结果：安全** | **违约率** | `violation_rate` (`violations / violation_checks`) | 正常结束的窗口中，最终共享状态破坏业务不变量的比例（① 任意库存/配额 `< 0`；② 剩余总量 + 已履约量 ≠ 初始总量；③ 落盘 Python 源码编译/测试不通过或丢失分支更新）。*注：崩溃窗口无最终状态，不计入分母* | RQ1 |
| **结果：有效** | **完成率** | `completion_rate` (`fulfilled / offered`) | 合法提交并通过校验、满足目标要求的任务数 ÷ 总任务数（场景②同时单列原生 Reducer 校验回滚导致的 `constraint_rejections`） | RQ1, RQ3 |
| **结果：效率** | **总耗时** | `total_time_ms` (`median / iqr / p95`) | 一次实验单元从启动并发图到全部分支结束的总墙钟耗时（ms） | RQ2, RQ3 |
| **结果：效率** | **修补耗时** | `repair_time_ms` (`median / iqr`) | 发生硬冲突的分支从首次冲突进入恢复到最终提交完成的耗时（ms） | RQ3 |
| **结果：成本** | **Token 消耗** | `input_tokens / output_tokens / tokens / cached_tokens` | 实验单元内所有大模型调用的输入、输出总 Token 及云端前缀缓存命中数 | RQ3 |
| **中间变量** | **工具查询次数 & 模型调用次数** | `queries` / `model_calls` | 实测只读工具与大模型的实际调用次数，直接验证缓存复用与自动合并的减负效果 | RQ3 |
| **中间变量** | **自动合并 / 总冲突** | `auto_merge_ratio` (`merged / (merged + hard_conflicts)`) | 被确定性合并器 0 Token 自动消化的冲突占总冲突（自动合并 + 进入修补）的比例 | RQ3 |
| **场景③专有** | **AST 一致率** | `ast_match_rate` | 修复结果源码的抽象语法树与 GitHub 人类历史合并提交完全一致的比例 | RQ3 |

---

## 6. 可检验假设与统计分析方案（Hypotheses & Statistical Analysis）

### 6.1 零假设（$H_0$）与备择假设（$H_1$）

设定显著性水平 $\alpha = 0.05$，由 `benchmarks/stats.py` 自动执行配对检验：

| 假设编号 | 对应 RQ | 零假设 $H_0$ | 备择假设 $H_1$ | 统计检验方法 |
| --- | --- | --- | --- | --- |
| **H1.1** | RQ1 | `local_repair` 与 `langgraph_last_value` 的**图崩溃率**无差异 | `local_repair` 图崩溃率显著更低（= 0） | McNemar 精确配对检验 |
| **H1.2** | RQ1 | `local_repair` 与 `langgraph_reducer` 的**违约率**（场景①/③）或**整窗拒绝率/完成率**（场景②带校验回滚）无差异 | `local_repair` 违约率更低（= 0）且完成率显著更高 | McNemar 精确配对检验 |
| **H2.1** | RQ2 | $N \ge 4$ 时 `local_repair` 与 `two_pl` 的**总耗时**配对中位差为 0 | `local_repair` 总耗时显著低于 `two_pl` | Wilcoxon 配对符号秩检验 |
| **H3.1** | RQ3 | `local_repair` 与 `full_rerun`（或 `whole_file`）在**总耗时 / Token 消耗 / 工具查询次数**上无差异 | `local_repair` 显著更低 | Wilcoxon 配对符号秩检验 |
| **H3.2** | RQ3 | 在 2×2 消融中，开启确定性合并器的主效应为 0 | 开启合并器显著减少模型调用数、Token 或总耗时 | 2×2 配对差值 + Wilcoxon |
| **H3.3** | RQ3 | 在 2×2 消融中，保留上下文局部修补的主效应为 0 | 局部修补显著降低工具查询次数、修补耗时或 Token | 2×2 配对差值 + Wilcoxon |

### 6.2 统计报告规范

所有实验结果的汇报均同时给出两层统计量：
1. **描述性统计（Descriptive Statistics）**：
   - 中心趋势：**中位数（Median）**与均值（Mean）；
   - 离散程度：**四分位距（IQR = Q3 − Q1）**、标准差（SD）与 95 分位（P95），杜绝只报单一平均值掩盖长尾波动；
   - 配对差值分布（每单元差值 $D_i$ 的中位数与 IQR）。
2. **推论性统计（Inferential Statistics）**：
   - 连续配对指标（总耗时、Token、工具查询次数）采用非参数 **Wilcoxon 符号秩检验**（$n \le 16$ 使用精确分布，$n > 16$ 使用含结与连续性修正的正态近似），避免对大模型延迟做不成立的正态分布假设；
   - 二元配对指标（崩溃、违约、完成）采用 **McNemar 精确二项检验**，报告 discordant pair 计数（`treatment_only` vs `control_only`）与双侧 $p$-value。

---

## 7. 效度威胁与控制措施（Threats to Validity）

### 7.1 构念效度（Construct Validity）
- **风险**：用规则函数模拟 Agent 无法衡量真实 LLM 的推理与修补能力；将“异常崩溃”与“状态违约”混为一谈会扭曲指标含义。
- **控制**：场景②与场景③全部 100% 调用真实大模型，工具返回真实商品描述与单价；明确分离 `crash_rate`（崩溃）、`violation_rate`（违约）与 `constraint_rejections`（回滚拒绝）。

### 7.2 内部效度（Internal Validity）
- **风险**：截取数据集前 20 条带来选择偏差；固定组执行顺序引入 API 时段与服务端缓存偏差；多组件同时变化导致变量混淆。
- **控制**：固定种子全池无放回随机抽样（`--seed 42`）；每单元内部 `rng.shuffle` 真随机打乱方案顺序；采用 $2 \times 2$ 正交析因消融独立剥离合并器与局部修补的贡献；全组共享同一初始提示词与业务约束描述。

### 7.3 结论效度（Conclusion Validity）
- **风险**：样本量偏小或 LLM 响应长尾波动导致仅看均值产生假结论。
- **控制**：采用同单元配对设计降噪；同时报告中位数、IQR 与 P95；所有核心对比均通过 Wilcoxon / McNemar 统计检验并报告 $p$-value。

### 7.4 外部效度（External Validity，如实声明的边界）
- **单一模型与温度**：主模型实验基于 DeepSeek Flash 兼容端点与 `temperature=0`，不同大模型在 JSON 遵循度与修补精度上可能存在差异。
- **并发到达与库存设定**：场景②通过起跑栅栏将同日订单对齐到同一版本快照，并将初始总库存设为恰等于总需求，属于高竞争压力分布，不代表低冲突常规流量。
- **单机异步环境**：协议对比在单机 Python `asyncio` + SQLite WAL 环境下开展，结论对应“2PL / OCC 并发控制协议”，不直接等同于分布式数据库集群表现。

---

## 8. 实验环境与标准复现命令

### 8.1 软件环境
- Conda 环境 `agentos`（Python 3.13，固定 `langgraph==1.2.22`，`aiosqlite>=0.20`）
- 共享状态存储：SQLite WAL（`SQLiteStore`）
- 模型配置：环境变量 `DEEPSEEK_API_KEY`（可选 `AGENTOS_MODEL_BASE_URL`、`AGENTOS_MODEL_ID`）

### 8.2 运行命令

```powershell
conda activate agentos

# 0. 全量功能与统计单元测试验收（无需 API Key）
python -m pytest -q

# 1. 场景①：并发配额微基准（无需 API Key）
python -m benchmarks.contention --suite main --agents 2 4 8 --trials 20 --delay 0.5 --seed 42 --output data/contention-main.json
python -m benchmarks.contention --suite ablation --split --agents 2 4 8 --trials 20 --delay 0.5 --seed 42 --output data/contention-ablation.json

# 2. 场景②：100% 真模型零售双仓库存规划（需 DEEPSEEK_API_KEY）
$env:DEEPSEEK_API_KEY = "YOUR_API_KEY"
python -m benchmarks.retail data/online-retail-ii.zip --suite main --agents 2 4 8 --windows 20 --seed 42 --output data/retail-main.json
python -m benchmarks.retail data/online-retail-ii.zip --suite ablation --agents 4 --windows 20 --seed 42 --output data/retail-ablation.json

# 3. 场景③：100% 真模型协同 Python 代码冲突修复（需 DEEPSEEK_API_KEY）
python -m benchmarks.python_replay data/git_good_bench.csv --cache data/replay-cache --suite main --limit 30 --seed 42 --output data/python-main.json
python -m benchmarks.python_replay data/git_good_bench.csv --cache data/replay-cache --suite ablation --limit 30 --seed 42 --output data/python-ablation.json
```

> 每次运行生成的 JSON 自动包含：`langgraph_version`、`langgraph_graph_module`、数据集 `sha256`、`seed`、抽样单元列表、逐条原始记录 `results`、统一指标汇总 `summary` 以及配对假设检验 `hypothesis_tests`。
