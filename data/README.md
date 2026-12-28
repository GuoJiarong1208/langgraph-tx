# 实验数据

查看历史结果直接读取 `results/` 下的 JSON，无需下载原始数据或调用模型。

| 场景 | 主实验 | 消融实验 | 补充实验 |
| --- | --- | --- | --- |
| 共享配额 | [main.json](results/contention/main.json) | [ablation.json](results/contention/ablation.json) | [delay/](results/contention/delay/) |
| 主备分配 | [split-main.json](results/contention/split-main.json) | [split-ablation.json](results/contention/split-ablation.json) | — |
| 零售双仓 | [main.json](results/retail/main.json) | [ablation.json](results/retail/ablation.json) | — |
| Python 代码冲突 | [main.json](results/python/main.json) | [ablation.json](results/python/ablation.json) | [paired.json](results/python/paired.json) |

- `contention/delay/` 的文件名是单次模拟推理时长（秒），每档跑 5 轮，单独用于绘制时延曲线。
- `python/paired.json` 的 `summary` 统计双方都进入恢复的 24 对案例，`hypothesis_tests` 覆盖全部 25 对。

## 下载原始数据

在仓库根目录运行（只需 Python 3.11+ 标准库），约 46 MB，自动校验 SHA-256 并保存到 `data/raw/`：

```bash
python data/download.py
```

本地重跑实验的结果默认写入 `data/runs/`（代码重放缓存写入 `data/replay-cache/`），这三个目录均已加入 `.gitignore`，不会覆盖 `results/`。

## 数据来源与校验和

| 数据集 | 许可 | 本地路径 | SHA-256 |
| --- | --- | --- | --- |
| [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)（Chen, 2012） | CC BY 4.0 | `data/raw/online-retail-ii.zip` | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` |
| [GitGoodBench Lite](https://huggingface.co/datasets/JetBrains/git_good_bench/tree/09ea69bd80fe88ad86a0919fc57b0eb357b6b04f)（Lindenbauer et al., 2025） | Apache-2.0 | `data/raw/git_good_bench.csv` | `b952d71899adfb09b8de913647b784c378a706d1951e17969d000d9101718b5e` |
