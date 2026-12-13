# AgentOS 并发状态运行时

AgentOS 为 LangGraph 节点提供共享状态快照、字段级版本追踪和乐观提交。节点在锁外执行，提交时协调器检测过期读取与并发写入，并对候选状态执行约束。项目支持内存与 SQLite WAL 两种共享状态后端。

- [项目设计与四人分工](基于%20LangGraph%20的多智能体并发状态管理与增量恢复设计文档.md)
- [A 模块实现与组员对接](docs/concurrency.md)
- [B 模块：三类合并器与业务约束（熊雅琪）](docs/mergers.md)
- [局部修补、工具暂存与评测复现](docs/recovery.md)
- [规范实验设计方案（析因/配对设计与假设检验）](docs/experimental_design.md)
- [实验设计、数据来源与图表方案](docs/experiments.md)
- [首轮实验后的改进计划](docs/improvements.md)
- [D 模块：一分钟演示、P10–P12 讲稿与答辩备查](docs/defense.md)

## 安装和验收

使用 Python 3.11 或更新版本。项目按设计固定 LangGraph 1.2.22。以下命令适用于 Windows PowerShell，首行的 `py` 也可用已安装的 Python 解释器替代。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m agentos.demo --compact
.\.venv\Scripts\python.exe -m agentos.demo_mergers --compact
```

主演示选取 UCI Online Retail II 中日期序号 40148、SKU 10125 的真实订单窗口：订单 489597 需求 1，订单 489654 需求 4，构造初始主仓 4、备仓 1。六种方法都由模型生成初始分配，并获得相同业务约束：原生默认通道报错；Reducer 对非法归约结果整窗拒绝且不修补；全程锁、仅合并、整轮重跑和局部修补分别展示串行、部分履约、重复查询与上下文复用。局部修补以 2 次目录查询完成两单并留下库存 0/0，整轮重跑为 3 次。去掉 `--compact` 可查看完整方法与状态 JSON。Retail 演示需要配置 `DEEPSEEK_API_KEY`；`agentos.demo_mergers` 和自动化测试无需真实模型密钥。

## 代码入口

| 位置 | 用途 |
| --- | --- |
| `src/agentos/tracker.py` | 节点快照、读集和待提交操作 |
| `src/agentos/coordinator.py` | 版本检查、合并、约束校验和提交结果 |
| `src/agentos/mergers.py` | 配额、JSON 路径、Python AST 合并与数值约束 |
| `src/agentos/demo_mergers.py` | 三类合并和约束拒绝的可复现演示 |
| `src/agentos/store.py` | 内存锁与 SQLite 事务 |
| `src/agentos/langgraph.py` | `StateGraph` 节点装饰器和修补回调 |
| `src/agentos/demo.py` | 单个 UCI Retail 并发窗口的六种模型驱动处理方式对比演示 |

## 推送到 GitHub

在 GitHub 建立空仓库后，将下面的地址换成你的仓库地址。在 `agentos` 目录运行以下命令。

```powershell
git remote add origin https://github.com/YOUR_USERNAME/agentos.git
git push -u origin main
```
