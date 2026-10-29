---
name: java-repo-api-completion-v4
description: 为 Java Git 仓库构建完整 API SQLite 与按目标 import 相关调用频率筛选的 HF2 CodeSage/FAISS 索引，并强制执行 API 召回、重排、Java 方法生成、编译反馈和 TF-IDF H1/JavaParser H2 API 反馈。适用于真实仓库中的 Java 方法补全或修复。
---

# Java 仓库 API 补全

始终以当前工作树为基线，不回滚仓库、不应用未知补丁、不覆盖无关改动。一次任务只创建一个 `.codex/java-api-completion/runs/<task-id>`，完整执行下面的流水线，不得因已有候选代码而跳过检索、重排或反馈。

## 1. 形成严格任务契约

1. 只读检查仓库根目录、构建系统、约束文件、相关 Java 源码和 `git status --short`。
2. 完整阅读 [references/task-schema.md](references/task-schema.md)，写入 `task.json`，再运行 `scripts/validate_task.py`。
3. 若存在 `controller/target.json`，原样复制目标路径、签名、记录行号、`location_policy` 和 `output_mode`。`context_hint` 表示记录行号只帮助选择附近上下文，不要求 base commit 中存在相交的方法。
4. CodeSage 查询必须逐字节等于 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`。受控实验必须直接读取 `controller/query.json`；路径、package、import、类名、构建信息与其他上下文不得加入向量查询。

## 2. 建立 API 索引

开始前完整阅读 [references/indexing.md](references/indexing.md)。索引只有一个写入入口：

1. 规范索引目录始终是 `.codex/java-api-completion/index`。开始时先检查其中的 `last_update.json`、`api_metadata.sqlite3` 和 `api_vectors.faiss`，不得先创建运行目录私有索引。
2. `scripts/build_repository_api_index.py` 在没有可复用规范索引时扫描当前仓库。它用 JavaParser 提取完整 API 并先分配 `api_id`，再删除精确目标方法；只选择与目标文件至少共享一个项目内部 import 的 Java 文件，不提高阈值、不截断文件数量、无内部 import 时不回退全部文件；每个 caller 对同一 callee 只计一次，频率至少为 2 的 API 进入 FAISS。
3. 构建入口不得包含 HumanEvo 路径或读取外部预计算 API JSON。必须使用用户指定的微调 CodeSage checkpoint；缺失依赖、模型或 FAISS 时停止并说明，不得静默换模型。

## 3. 召回、重排和生成

开始前完整阅读 [references/workflow.md](references/workflow.md)。

1. 运行 `scripts/java_api_search.py --repo "$PWD" --state-dir .codex/java-api-completion/index --query-json .codex/java-api-completion/controller/query.json --top-k 50`，保存含原始 query 对象的 `codesage-top50.json`。不得改用运行目录私有索引。
2. 使用 `scripts/rerank_contract.py`：候选按 `api_id` 去重；用 task ID 确定性打乱原始 top 30，并向 judge-v1 展示文档和截断源码；要求模型输出完整 top 30 顺序。重排失败时完整回退 CodeSage 原顺序，`rerank.json` 必须保存 `reranked_api_ids`。
3. 生成使用重排 top 15。目标上下文使用完整目标文件并省略目标方法；目标不存在时在记录位置插入占位标记。
4. 相似方法先按签名和文档语义相似度取前 30，再从中保留至少调用一个推荐 API 的最多 4 个方法。API 重叠只作布尔筛选，不参与相似度分数。每段源码最多 2600 字符，总计最多 8000 字符。
5. 推荐 API 仅展示 ID、类型、签名、owner、父类、package、频率和 docstring，不展示 API 实现源码。生成模型返回一个可替换的完整 Java 方法，保持声明、修饰符、泛型、参数、返回类型、throws 和注解，不包含外层类。

每个 LLM 阶段都是独立请求，必须保存 prompt、原始 response 和解析 JSON，不依赖隐藏对话历史。

所有文件名和目录必须严格采用 `references/workflow.md` 的 Python v4 对齐布局；不得用 `initial.java`、平铺的 `h1-evidence.json`/`h2-evidence.json`、`compile/summary.json` 或 `run-summary.json` 替代强制产物。

## 4. 编译反馈

1. 当前 base commit 能唯一定位目标方法时，在临时仓库副本中替换候选，使用项目原生 Maven/Gradle 编译命令，只编译不运行测试；绝不修改真实工作树。
2. 先确认基线可编译。基线失败属于环境问题，不得伪造成候选错误。
3. base commit 中目标不存在时，使用 JavaParser 对独立完整方法做语法与声明校验，并把模式明确记录为 `standalone_parse_only`；不得借助黄金补丁制造可替换目标，也不得把该结果声称为完整项目编译通过。
4. 候选编译失败时，使用真实诊断发起独立修复请求；允许调整算法和 API，而非仅改语法。每轮修复后重新检查，最多 3 轮。

## 5. TF-IDF H1 与 JavaParser H2 反馈

1. H1 查询由目标签名、文档和当前候选代码组成，固定读取 `.codex/java-api-completion/index/api_metadata.sqlite3`，使用平滑 IDF、对数 TF 和余弦相似度检索 top 20；诊断只展示前 5 个完整 API 源码。
2. H2 固定读取同一个规范 SQLite，用 JavaParser 提取候选中的方法调用和构造器调用，结合名称、receiver/type 和 arity 匹配定义，最多保留 24 个调用、每个调用 5 个定义和每个定义 3 个非目标用例。
3. 独立诊断必须核对语义、receiver、参数、返回值、状态、副作用、异常和边界，引用 `H1A*`/`H2*` 证据并输出 `retain` 或 `repair`。
4. 只有 `repair` 才发起另一个独立修复请求；JSON 格式错误最多重试一次。证据不足时保留候选，不为凑 API 调用而改代码。

## 6. 强制阶段和最终交付

固定顺序为：精确查询召回 → 重排 → 上下文构建 → 初始生成 → 编译/独立解析反馈 → H1/H2 取证 → API 诊断 → 条件修复 → 最终方法。任一步失败都必须停止并报告，不能将部分流程伪装为成功。

受控实验的 `output_mode=standalone_method`：最终方法保存到运行目录 `final.java`，不写入项目源码。普通编辑任务仅能修改 `allowed_scope.paths`，最后运行用户允许的验证命令与 `git diff --check`，并报告索引版本、阶段产物、命令退出码和遗留风险。
