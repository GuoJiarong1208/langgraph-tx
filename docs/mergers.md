# B 模块：确定性合并器与业务约束

负责人：熊雅琪。对应设计稿中的配额、JSON 字典路径、Python AST 三类合并策略与业务约束校验。

实现入口为 `src/agentos/mergers.py`，统一从 `agentos` 导入公开 API；测试在 `tests/test_mergers.py`。已有 `tools.merge_json` 是 JSON 三方合并底层实现，本模块复用它；已有 `merge_python` 仍是文本合并接口，新 AST 策略通过 `PythonASTMerger` / `merge_python_ast` 使用。

## 与协调器的协议

三类对象均可作为 `CommitCoordinator(..., merger=...)` 的同步回调。输入是 `MergeRequest`，包含基线、当前快照、读集、原写操作、提案与冲突字段。成功时返回**原写集对应的绝对值补丁**，失败返回 `None`，由协调器生成版本冲突并交给局部修补模块。

内置策略只自动合并一次写入**一个顶层字段**的事务。多字段提案可能含有“读旧预算，再据此更新另一字段”等依赖，当前接口没有字段间依赖图，因此保守拒绝。不能为了绕过此限制而拆开本应原子提交的业务操作；这种情况应使用理解业务语义的自定义合并器，或局部修补重新计算整个提案。JSON 文档内部路径间的业务关系必须由约束表达。

协调器在版本检查后调用合并器，再把补丁覆盖到最新状态上，对整个候选运行约束。约束失败时，不发布任何状态或版本更新。写集外过期读取及字段集合变化继续由 A 模块拒绝，不能通过合并绕过。

## 配额与约束

```python
from agentos import CommitCoordinator, MemoryStore, QuotaMerger, nonnegative, at_most

coordinator = CommitCoordinator(
    MemoryStore({"budget": 100}),
    merger=QuotaMerger(),
    constraints=[nonnegative("budget"), at_most("budget", 100)],
)

# 在异步节点中：
# tx = await coordinator.begin()
# tx.add("budget", -30)
# result = await coordinator.commit(tx)
```

`QuotaMerger` 仅处理 `AddValue`，按 `current + delta` 计算，不把 `set` 的绝对值猜测成增量。类型变为非数值或重放增量导致非有限浮点结果时拒绝合并。余额 100 上的两个并发扣款 40 和 30 最终为 30；扣款 60 和 50 时，第二次候选为 -10，非负约束拒绝它，已提交余额 40 和版本 1 保持不变。

`nonnegative(*fields)` 检查所列字段为有限且非负的数值；`at_most(field, maximum)` 检查有限数值上限。缺失、布尔值、字符串和 NaN / Infinity 均不能通过。上限必须是有限数值。两者均返回符合现有接口的同步函数：通过返回 `None`，失败返回可传给修补器的原因。

多个字段的业务约束可直接编写，例如：

```python
def allocation_limit(state):
    if state["flight"] + state["hotel"] > state["total"]:
        return "机票和酒店总支出超过预算"
    return None
```

约束在新鲜提交和合并提交上都会执行；初始化状态应由调用方保证合法。同步约束只做快速、无副作用的检查，不调用模型、网络或外部测试命令。

## JSON 字典路径

```python
from agentos import CommitCoordinator, DictPathMerger, MemoryStore

coordinator = CommitCoordinator(
    MemoryStore({"doc": {"name": "A", "settings": {"theme": "light"}}}),
    merger=DictPathMerger(),
)
```

节点先读取文档副本，在副本上修改路径，再通过 `tx.set("doc", document)` 提交。基线、当前与提案均须为字典。不同子路径的修改可合并；同一路径相同修改可接受；删除与修改竞争、同一路径不同替换会冲突。缺失键与值为 `None` 严格区分；数组作为整体值比较；布尔值、整数与浮点值按类型区分。候选仍需满足跨路径约束，例如 `low <= high`，路径不重叠不代表业务兼容。

## Python AST

```python
from agentos import CommitCoordinator, MemoryStore, PythonASTMerger

coordinator = CommitCoordinator(
    MemoryStore({"source": "def a():\n    return 1\n\ndef b():\n    return 2\n"}),
    merger=PythonASTMerger(),
)
```

合并器解析并编译检查三个输入，在顶层函数、异步函数、类之间比较不带行列号的 AST。修改不同已有定义时选取对应节点，保留模块语句与定义的执行顺序，再以 `ast.unparse` 生成候选并编译检查。类作为一个合并单位，同一类内不同方法的竞争仍保守视为冲突。没有执行候选代码。

以下情况返回 `None`：同一定义的不兼容修改；重复的顶层定义；语法或编译检查失败；双方均有实质修改时发生定义增删、重排、模块语句修改，以及函数/方法参数、装饰器、继承关系等接口变化。接口检查故意比“检测直接调用者”更保守，以免漏掉别名或动态调用。单方未修改和双方 AST 相同的情形直接保留对应源码。

AST 合成会规范化格式并丢弃注释，因此不是保持文件排版的编辑器。语法正确也不证明行为兼容。需要通过项目测试才能发布时，沿用 C 模块的 `RecoveryPolicy(validate=python_validator(...))`：回归命令在提交锁外运行，提交前重新核对验证快照版本。详细接入见 [局部恢复说明](recovery.md)。

## 复现与验收

在仓库根目录运行，无需模型 API 或密钥：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_mergers.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m agentos.demo_mergers
```

测试覆盖内存与 SQLite 上的配额/文档/代码合并、候选违反约束时不发布、版本递增、嵌套路径删除和空值、重叠路径与数组冲突、类型与溢出、Python 模块执行顺序、类/异步函数合并、签名与布局冲突，以及多字段提案的保守拒绝。

`tests/test_recovery.py` 同时用文本策略和 AST 策略验证两个 LangGraph 分支竞争的完整流程：业务回归测试通过才发布候选；合并后的代码若语法正确但业务断言失败，拒绝该候选并保持已提交版本。

Windows 默认临时目录不可访问或导出路径过长时，可指定较短、尚未使用的目录，例如 `-p no:cacheprovider --basetemp=.venv/t3`。pytest 会清空指定的 basetemp，务必只指定专用测试目录，不能填项目根目录或包含需保留文件的目录。

2026-11-26 本地验收：Windows、Python 3.13、LangGraph 1.2.22；完整测试命令 `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp=.venv/t3` 输出 `74 passed in 9.21s`，其中新模块测试 43 项，既有恢复测试新增 AST 参数组合 2 项。四组演示均运行成功。耗时是本机这次测试套件运行时间，不是单次合并性能指标。

演示依次展示：配额兼容合并、配额越界拒绝、JSON 不同路径合并、Python 不同函数合并。每组尝试均先取得同一版本快照，再发起两个提交，输出首次和第二次状态以及最终共享状态。演示和测试只能说明其覆盖条件下的正确性，不是完整评测，也不宣称固定的小于 2ms 性能。
