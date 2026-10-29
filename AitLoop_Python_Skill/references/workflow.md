# 工程流水线

## 1. 意图理解与澄清

先读取仓库结构、约束文件和 Git 状态，再判断是否需要多轮澄清。仅当不同答案会改变行为、公开接口、目标范围、兼容性、依赖或验收标准时暂停；能从仓库可靠确定的信息直接填写。

将结论写为 `task.json` 并运行 `scripts/validate_task.py`。向量查询必须原样读取 `retrieval.query`，其文本固定为 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`。禁止模型重新概括查询，仓库路径、目标文件、类、导入、约束等不混入查询。

## 2. 索引、召回与重排

1. `git status --short`，保存基线 diff 和 HEAD。
2. 按 [indexing.md](indexing.md) 检查现有 SQLite/FAISS。缺失或不匹配时扫描当前仓库，按固定至少 1 个内部 import 重叠和 `api_id` 频率重建。
3. 解析目标文件/限定名；若存在 `controller/target.json`，原样保留其中的 `start_line`/`end_line`。普通编辑模式用该范围区分同名 AST 函数；`location_policy=context_hint` 时优先使用重叠函数，但找不到时将该范围作为补丁后行号提示，继续构造 base-commit 上下文。补全 `target_files`、`target_symbols`、`allowed_scope` 后重新验证任务。
4. 用 `python_api_index.py search --query-json ... --top-k 50` 编码精确查询，FAISS top 50，并保留检索输出中的 query 对象及哈希。
5. `build_rerank_prompt` 展示去重后的 CodeSage top 30 的文档和截断源码，并按 task ID 确定性打乱 display number。重排模型必须输出全部 30 个候选的最终顺序；解析失败时保留 CodeSage 原顺序。
6. 取重排 top 15 进入生成上下文。

重排需核对行为、receiver/类、参数、返回结构、状态修改、异常和包上下文；“语义相关”不等于“会被目标直接调用”。

## 3. 上下文与初始补丁

目标文件上下文使用完整目标文件，并删除目标函数的装饰器、声明和实现，替换为占位标记。目标 AST 不存在时在记录行号插入占位标记；目标文件不存在时上下文为空。

相似函数从当前仓库 SQLite 中产生：先按函数签名+docstring 与目标的词向量余弦取前 30，再保留 `call_edges` 至少包含一个重排推荐 API 的函数，最多 4 个。API 重叠只作布尔筛选，不参与相似度分数；单个源码最多 2600 字符，总计最多 8000 字符。

初始生成采用 rich context、no API source：推荐 API 展示类型、签名、类、包、频率和 docstring，不展示实现源码；API 源码只作为重排、H1/H2 诊断证据。生成模型只输出一个完整可替换函数。

## 4. 编译反馈

使用 `scripts/compile_check.py` 执行 `python -m py_compile`。目标可定位时将候选替换到临时目标文件副本；目标函数或目标文件在 base commit 中不存在时编译独立候选文件。失败时 `build_compile_feedback_prompt` 提供候选代码、目标静态上下文和真实编译 stdout/stderr；允许根据需要调整实现、控制流、算法及 API 选择，不再限定为语法修改。保留用户需求、公开调用契约和已授权文件范围，不发送真实测试输出或参考目标实现。

编译修复后重新执行真实编译。仅以 `py_compile` 的退出码判定：0 则保留代码、停止模型调用；非 0 才将真实 stdout/stderr 反馈给模型。不对候选额外运行 AST/同名/单函数数量检查；import、辅助类或函数本身不触发修复。AST 只用来定位原文件的替换位置。超时或源文件/环境错误单独报告，不作为模型修复输入。编译失败不能覆盖上一版可编译代码。

编译反馈作为独立阶段保存候选和 trace。用户要求手动测试时在此交付，不自动运行测试、分析日志或改写失败集；等待用户给出下一阶段输入。API 阶段以编译后的代码为基线，不重新加载初始生成代码。编译通过只是语法检查结果，不是功能正确性证明。

## 5. H1/H2 API 反馈

H1 使用 `scripts/tfidf_evidence.py`，任务配置为：

```json
{"tfidf": {"top_k": 20, "full_source_top_k": 5}}
```

检索器 `scripts/tfidf_retriever.py` 与当前 TF-IDF 实验使用同一实现，放在 skill 内以保持自包含；不导入 HumanEvo 评测脚本，也不依赖克隆检测工具。

查询拼接目标签名、docstring/功能描述和当前候选代码；API 文档拼接限定名、名称、签名、docstring 和源码。采用标识符分词、snake/camel 拆词、停用词过滤、对数 TF、平滑 IDF 和余弦相似度。检索 SQLite 全部 API，不使用 CodeSage 的频次门槛；排除目标 API ID 及同路径同名目标记录。

输出 `candidate_pool`，证据 ID 为 `H1A1` 等，记录 `tfidf_score`。默认最多 20 个正分候选；保留全部候选源码供修复阶段按引用取用，诊断提示词仅展示前 5 个完整源码，其余保留签名、描述和结构信息。目标 JSON 包含 `api_id`，或包含 `path`/`file_path` 和 `name`/`qualified_name`，并提供 `signature`、`docstring`。

```bash
python scripts/tfidf_evidence.py --code /abs/run/candidate.py \
  --database /abs/repo/.codex/python-api-completion/index/api_metadata.sqlite3 \
  --target-json /abs/run/target.json --top-k 20 --full-source-top-k 5
```

H2 使用 `scripts/api_evidence.py`：从候选代码 AST 提取调用表达式、receiver、位置参数和关键字参数；结合 import、目标类/模块和 SQLite 元数据解析最多 5 个 API 定义；每个定义附最多 3 个 `call_edges` 中的非目标使用示例。

API 反馈必须分成两个全新的 LLM 请求：

1. 诊断请求接收当前代码、目标信息、完整 H1/H2，输出 `repair|retain`、精确代码行、证据引用和具体建议。
2. 只有 `repair` 才发修复请求；该请求接收原代码、解析后的诊断和按引用筛出的证据，不继承诊断会话上下文。

TF-IDF 相似度不是行为等价证明。采用适度宽松但需要具体证据的筛选；修复前必须核对参数、返回、状态、副作用、异常和边界。输出解析失败时最多做一次“仅改格式”的新请求。

## 6. 局部修复、测试与报告

编译反馈产物 -> H1/H2 证据 -> 独立诊断 -> 按选中证据修复 -> API 阶段产物。API 阶段不自动重新进入编译反馈或做测试回滚。应用时只修改诊断精确定位的范围和 allowed scope；达到 `max_repair_rounds`、同一错误指纹连续两轮、需要扩大范围或依赖缺失时停止并报告。

反馈结束后按用户约定运行 `validation_commands` 和仓库原生测试；用户自行测试时交付候选与命令，不代为执行或更新失败清单。除非用户明确要求，不把测试输出回送给编译/API 反馈模型。最后运行 `git diff --check`，输出基线至当前 diff、命令/退出码、通过/失败或未执行、artifact 路径、索引代次和未解决风险。

以下 artifact 是强制验收契约，不是建议。所有文本文件必须非空，所有 JSON 必须可解析；`codesage-top50.json.query` 与 `task.json.retrieval.query` 必须逐字段等于控制器 query：

```text
task.json
codesage-top50.json
rerank-prompt.txt / rerank-response.txt / rerank.json
target-context.txt / similar-context.txt
generation-prompt.txt / generation-response.txt / candidate.py
compile/round-*.json
api/h1.json / api/h2.json
api/diagnosis-prompt.txt / api/diagnosis-response.txt / api/diagnosis.json
api/repair-prompt.txt / api/repair-response.txt / api/repair.json  # 仅 decision=repair
final.py
```

只有这些必需产物全部满足后，`final.py` 才是有效结果。普通编辑模式可在随后应用它；`output_mode=standalone_function` 时必须停在独立产物，不得写入项目源码。不能以“已经加载 Skill”“已经调用过检索脚本”或“最终代码可编译”代替完整流程验收。
