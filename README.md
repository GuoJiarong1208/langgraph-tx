# AgentOS

基于 LangGraph 的多智能体并发状态管理与增量恢复运行时。

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3B6CB7?style=flat-square)
![LangGraph 1.2.22](https://img.shields.io/badge/LangGraph-1.2.22-3F6B35?style=flat-square)
![Storage SQLite WAL](https://img.shields.io/badge/Storage-SQLite%20WAL-475569?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

[系统架构](docs/architecture.md) · [实验评测](docs/evaluation.md) · [项目报告](report/项目设计与实现报告.md) · [实验数据](data/README.md)

---

在多智能体协作任务中，多个节点往往需要并发读写同一份共享状态。这类负载有一个显著特征：节点读取状态后，通常要花数秒至数分钟调用大模型推理或查询外部工具，而最终写回状态仅需几毫秒。

在这样的时间比例下，现有方案各有局限：原生 LangGraph 的默认通道在同一超步并发写同一字段时会直接抛出 `InvalidUpdateError` 中断，改用 Reducer 后若遇到业务约束违例也只能整批撤回；传统悲观锁（2PL）在推理期全程持锁，使并发退化为串行；朴素乐观控制（Naive-OCC）则在检测到版本变动后丢弃前期全部工具查询与推理上下文，从头重跑。

AgentOS 以非侵入式扩展包形式接入 LangGraph 节点与 `ToolNode`：节点在锁外基于隔离快照并行推理，写操作先暂存在私有区域；进入提交临界区后，系统核对读写版本，能自动合并的修改直接合并并通过业务约束落盘；发生无法合并的冲突时，仅保留仍然有效的工具缓存和对话前缀，由大模型局部调整失效的决策，必要时通过短期独占租约兜底收敛。

![AgentOS 分层架构](docs/figures/architecture.svg)

## 核心实测结果

以下结果提取自 [data/results/](data/results/) 正式存档（`langgraph==1.2.22`，真实模型场景统一使用 `DeepSeek-V4.1-Flash-1017`；完整统计、消融实验与显著性检验见 [docs/evaluation.md](docs/evaluation.md)）：

| 场景 | 策略 | 图中断 / 状态违约 | 完成率 | 整批中位耗时 | 主要成本与指标 |
| --- | --- | --- | ---: | ---: | --- |
| **零售双仓库存规划**<br>UCI Online Retail II，`N=8`，20 窗 | 原生默认通道 | 20/20 中断 | 0.0% | 1.94 s | 同超步并发写触发异常 |
| | 原生 Reducer | 0 / 0 | 0.0% | 1.95 s | 20/20 整窗约束拒绝 |
| | 悲观锁 2PL | 0 / 0 | 100.0% | 13.57 s | 160 次查询 · 41,112 Token |
| | 整轮重跑（Naive-OCC） | 0 / 0 | 100.0% | 13.49 s | 520 次查询 · 134,084 Token |
| | **AgentOS 完整方案** | **0 / 0** | **98.1%** | **5.69 s** | **160 次查询（-69.2%）· 72,388 Token（-46.0%）** |
| **Python 代码冲突修复**<br>GitGoodBench Lite，24 恢复配对 | 整文件再生 | 0 / 0 | 29.2% | 30.09 s | 399,542 输入 Token · 16.7% AST 一致 |
| | **AgentOS 完整方案** | **0 / 0** | **83.3%** | **20.54 s** | **22,498 输入 Token（÷17.8）· 50.0% AST 一致** |
| **主备分配微基准**<br>合成负载 `delay=0.5s`，`N=8` | 2PL / 整轮重跑 | 0 / 0 | 100% / 62.5% | 4.30 / 2.88 s | 吞吐 1.86 / 1.73 agents/s |
| | **AgentOS 完整方案** | **0 / 0** | **99.4%** | **0.81 s** | **吞吐 9.53 agents/s（5.3× vs 2PL）** |

## 快速开始

### 安装

需要 Python 3.11 或更高版本，项目固定依赖 `langgraph==1.2.22`。以 Windows PowerShell 为例：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import agentos; print(agentos.__file__)"
```

### 最小示例

使用 `@concurrent_node` 包装异步节点，通过 `current_tracker()` 读取快照并登记增量；版本校验、自动合并与非负约束在提交时由 `CommitCoordinator` 自动完成：

```python
import operator
from typing import Annotated, TypedDict
from agentos import CommitCoordinator, QuotaMerger, SQLiteStore, concurrent_node, current_tracker, nonnegative

class GraphState(TypedDict):
    qty: int
    commits: Annotated[list[dict], operator.add]

store = await SQLiteStore.open("state.sqlite3", "run-001", {"primary": 10, "backup": 8})
coordinator = CommitCoordinator(
    store,
    merger=QuotaMerger(),
    constraints=[nonnegative("primary", "backup")],
)

@concurrent_node(coordinator)
async def reserve(state: GraphState):
    tx = current_tracker()
    take_primary = min(tx["primary"], state["qty"])
    if take_primary:
        tx.add("primary", -take_primary)
    if state["qty"] > take_primary:
        tx.add("backup", -(state["qty"] - take_primary))
    return None
```

若需要跨重启幂等去重、冲突后局部修补、只读工具缓存与外部写入暂存，可进一步为 `@concurrent_node` 配置 `RecoveryPolicy` 并在 `ToolNode` 中挂载 `ToolStagingProxy`，详见 [docs/architecture.md](docs/architecture.md)。

### 运行评测

查看历史结果可直接读取 [data/results/](data/results/)；本地复现前先通过标准库脚本下载并校验公开数据集：

```powershell
New-Item -ItemType Directory -Force -Path data/runs | Out-Null
.\.venv\Scripts\python.exe data/download.py

# 共享配额与主备分配微基准（无需 API Key）
.\.venv\Scripts\python.exe -m benchmarks.contention --suite main --split --output data/runs/contention-split-main.json

# 零售双仓与 Python 代码冲突（需配置 DEEPSEEK_API_KEY）
.\.venv\Scripts\python.exe -m benchmarks.retail data/raw/online-retail-ii.zip --suite main --output data/runs/retail-main.json
.\.venv\Scripts\python.exe -m benchmarks.python_replay data/raw/git_good_bench.csv --cache data/replay-cache --suite paired --output data/runs/python-paired.json
```

## 仓库结构

| 路径 | 说明 |
| --- | --- |
| `src/agentos/models.py`、`tracker.py` | JSON 状态类型校验、隔离快照与读写集/键集合版本追踪 |
| `src/agentos/coordinator.py`、`store.py` | 乐观提交协调器、提交指标、内存锁与 SQLite WAL 存储及租约等待 |
| `src/agentos/mergers.py` | 配额、JSON 路径、Python AST 三类确定性合并器与数值约束 |
| `src/agentos/recovery.py`、`langgraph.py` | `RecoveryPolicy`、局部修补与独占租约兜底、`@concurrent_node` 接入 |
| `src/agentos/tools.py`、`delivery.py` | `ToolStagingProxy`、`python_validator`、`DeliveryWorker` 顺序文件导出与幂等 HTTP |
| `benchmarks/` | 三组评测脚本（`contention.py`、`retail.py`、`python_replay.py`）、模型调用封装与配对统计 |
| `data/` | 正式实验结果存档（`results/`）、数据下载脚本（`download.py`）与 [数据索引](data/README.md) |
| `docs/` | [系统架构与实现细节](docs/architecture.md)、[实证实验研究](docs/evaluation.md) |
| `report/` | [项目设计与实现报告](report/项目设计与实现报告.md)、[项目汇报幻灯片](report/未闻队名_项目汇报.pptx) |

## 团队与数据引用

由**熊雅琪、程心妍、郭佳荣、崔可喻**共同完成，详细分工见 [项目设计与实现报告](report/项目设计与实现报告.md#5-小组分工)。

公开数据集来源：
- Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
- Lindenbauer, T., Bogomolov, E., & Zharov, Y. (2025). *GitGoodBench: A Novel Benchmark For Evaluating Agentic Performance On Git*. REALM 2025, 272–288. https://doi.org/10.18653/v1/2025.realm-1.19
