# 实验后改进建议（A/B/C 分工）

D 组在搭完五方案对照基准（`benchmarks/contention.py`、零售五 arm、场景三真实重放）并跑出首轮数据后，整理出以下可改进点。按模块归属分工给 A/B/C，均附实测证据与预期收益。D 自己的实验参数与数据量问题不在此列。

## A（郭佳荣）：协调器与存储层

1. **租约轮询改为退避/唤醒式**。`store.py` 的 `_write` 与 `exclusive` 在租约被占用时固定 `sleep(0.025)` 空转，串行兜底和 two_pl 对照下白白贡献延迟（微基准里 local_repair 单次修补含租约等待约 20–80ms）。建议改成 2ms 起步的指数退避（上限 50ms）或事件通知唤醒，并补一个并发抢租约的测试。
2. **协调器缺少结构化指标接口**。目前 benchmark 只能从图更新记录里反解析 committed/merged/conflict 次数。建议给 `CommitCoordinator` 加轻量计数器，或让 `CommitResult` 携带机器可读的分类字段（version/constraint 冲突区分已有，补一个汇总入口即可），D 的评测采集会更稳。
3. **（可选）Conflict 附带结构化过期读列表**。写集外过期读被拒绝时，把过期字段名列表结构化进 `Conflict`，修补器就能只重读这些字段而不是整轮重来，减轻 C 的修补延迟。

## B（熊雅琪）：合并器

1. **QuotaMerger 放开纯增量多字段子集**。当前 `len(writes) != 1` 直接拒绝，文档里说明的理由（字段间依赖）成立，但当写集**全部**是 `AddValue` 纯数值增量时，各字段独立 rebase 不存在依赖问题，可以安全合并。建议只放开这个子集（含 `SetValue` 的混合提案仍拒绝），并在 `docs/mergers.md` 写明安全边界。实测收益：零售双键库存分配（primary+backup 同时扣减）目前全部落入修补通道，放开后变成零 Token 自动合并，预期 merge_only 与 local_repair 的合并率、履约率同步上升，Token 和延迟下降。
2. **（可选，低优先级）DictPathMerger 数组对齐**。数组目前按整体值比较，长数组文档冲突率高，可考虑接 `difflib` 做路径级对齐。

## C（程心妍）：局部修补与工具暂存

1. **确定性优先、模型兜底的修补策略**。目前模型模式下 `repair` 直接调模型；实测零售确定性 allocate 能解决大部分库存冲突。建议在 `RecoveryPolicy` 支持组合策略（先试零 Token 确定性重算，无解再调模型）。预期零售模型实验 Token 下降约一半，同时免疫第三方中继站随机返回 null 的噪声（本轮 4/20 履约缺口全部由此造成）。
2. **超大冲突块的分片或降级**。场景三实测 3/7 失败均为冲突区域输出超过 8192 Token 被截断（sublimelsp 一例烧了 49152 Token 仍失败）。建议修补器支持按冲突块分片逐块修补，或在区域超过预算时直接降级串行兜底，避免"烧完 Token 仍失败"。
3. **修补超时默认值与真实模型延迟脱节**。`repair_timeout` 默认 15s 对真实模型生成太小（benchmark 被迫调到 30s/120s）。建议把默认值、lease 上限（15s）与模型延迟的关系写进文档，避免使用者踩坑。

## 附：本轮已完成的 D 侧工作（供 A/B/C 了解上下文）

- 修复 `delivery.py` 文件导出在 Windows 下超过 260 字符路径上限导致的 `file_export_error`（5 个测试曾因此失败，现 74 全绿）。
- 新增 `benchmarks/contention.py`（场景①微基准，五方案对照，种子负载共享）。
- 零售 benchmark 补全五方案对照（native/two_pl/full_rerun/merge_only/local_repair）。
- 模型调用健壮性：网络重试、null 响应重试与 Token 累计、超时参数适配。
- 真实数据集（UCI Retail II、GitGoodBench Lite）已下载到 `data/`，目录已加入 `.gitignore`。
