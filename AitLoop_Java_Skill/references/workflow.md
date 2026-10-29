# Java v4 工程流水线

Java v4 与已经跑通的 Python v4 使用相同的阶段顺序、查询契约和产物布局；差异仅限 JavaParser 静态分析、Java CodeSage checkpoint、Java 方法代码和 Maven/Gradle 编译方式。

## 1. 精确任务与查询

1. 读取 `.codex/java-api-completion/controller/query.json` 与 `controller/target.json`。
2. `task.json.retrieval.query` 必须逐字段等于控制器 query，固定包含 `func_name`、`docstring_brief`、`docstring_detail`、`text` 和 `sha256`。
3. `text` 必须逐字节等于 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`，不得由模型自行概括。
4. `target_symbols[].path`、签名、记录行号、`location_policy` 和 `output_mode` 必须原样保留。
5. 写入 `task.json` 后必须运行 `scripts/validate_task.py`，失败时停止，不得继续伪造后续产物。

## 2. 索引、召回与重排

1. 按 [indexing.md](indexing.md) 检查规范目录 `.codex/java-api-completion/index`。索引缺失或不匹配时扫描当前仓库，按固定至少 1 个项目内部 import 重叠构建；不得从外部预计算 API JSON 导入。
2. 用精确 query 和 `--state-dir .codex/java-api-completion/index` 执行 Java CodeSage 检索，保存 `codesage-top50.json`；其中 `query` 必须等于控制器 query、`top_k` 必须为 50、`candidates` 必须非空。
3. 去重后取原始 top 30，以 task ID 确定性打乱展示顺序，向 judge-v1 展示文档和截断源码，并要求输出全部 30 个候选的最终顺序。
4. `rerank.json` 保存 `reranked_api_ids`；解析失败时完整回退 CodeSage 原顺序。
5. 重排后 top 15 进入生成上下文。

## 3. 上下文与初始生成

目标上下文保存为 `target-context.txt`，使用完整目标文件并省略目标方法体。目标方法不存在时在记录行号插入占位标记；目标文件不存在时上下文为空。

相似方法上下文固定从 `.codex/java-api-completion/index/api_metadata.sqlite3` 读取并保存为 `similar-context.txt`：先按签名与文档语义相似度取前 30，再保留调用至少一个推荐 API 的方法，最多 4 个。API 重叠只作布尔筛选，不参与相似度分数；单段源码最多 2600 字符，总计最多 8000 字符。

生成提示只展示推荐 API 的 ID、类型、签名、owner、父类、package、频率和 docstring，不展示 API 实现源码。初始结果必须是一个完整可替换 Java 方法，保存为 `candidate.java`。

## 4. 编译或独立解析反馈

1. 能唯一定位目标方法时，在临时仓库副本中替换候选，执行项目原生 Maven/Gradle 编译命令；不运行测试，不修改真实工作树。
2. 先验证基线，基线失败记为环境问题，不得作为候选修复依据。
3. 目标方法或文件不存在时，用 JavaParser 对独立候选做语法解析，模式记为 `standalone_parse_only`。只以解析错误判定失败；匿名类或 lambda 内的嵌套方法不能因为方法计数大于 1 而被误判。
4. 每一轮必须从 `compile/round-1.json` 开始保存为 `compile/round-<n>.json`。`compile/summary.json` 可以额外生成，但不能代替轮次文件。
5. 编译失败时把真实诊断交给独立修复请求，最多 3 轮；每轮修复后重新检查。

## 5. TF-IDF H1 与 JavaParser H2 API 反馈

1. H1 查询拼接目标签名、文档和当前候选代码，对规范目录的完整 SQLite API 库执行平滑 IDF、对数 TF 和余弦相似度检索 top 20；诊断提示展示前 5 个完整 API 源码。结果保存为 `api/h1.json`。
2. H2 读取同一个规范 SQLite，用 JavaParser 提取候选的方法调用和构造器调用，结合名称、receiver/type 和 arity 匹配定义与非目标用例。结果保存为 `api/h2.json`。
3. 诊断必须是新的独立 LLM 请求，保存 `api/diagnosis-prompt.txt`、`api/diagnosis-response.txt` 和 `api/diagnosis.json`，决策只能为 `retain` 或 `repair`。
4. 只有 `decision=repair` 时才发起另一个独立修复请求，并保存 `api/repair-prompt.txt`、`api/repair-response.txt` 和 `api/repair.json`。
5. 最终完整方法保存为 `final.java`，且必须与控制器接受的输出逐字一致。

## 6. 强制产物契约

以下布局与 Python v4 一致，仅把 `.py` 改为 `.java`。所有文本必须非空，所有 JSON 必须可解析：

```text
task.json
codesage-top50.json
rerank-prompt.txt
rerank-response.txt
rerank.json
target-context.txt
similar-context.txt
generation-prompt.txt
generation-response.txt
candidate.java
compile/round-1.json                 # 至少一个 round-*.json
api/h1.json
api/h2.json
api/diagnosis-prompt.txt
api/diagnosis-response.txt
api/diagnosis.json
api/repair-prompt.txt                # 仅 decision=repair
api/repair-response.txt              # 仅 decision=repair
api/repair.json                       # 仅 decision=repair
final.java
```

`query.json`、`target.json`、`generation-context.json`、`compile/summary.json` 和 `run-summary.json` 可以作为额外调试信息存在，但都不是强制产物，也不能替代上面的文件。

控制器验收内容固定为：控制器 query 精确一致；`task.json.retrieval.query` 精确一致；目标路径与行号保留；CodeSage top 50 非空；`rerank.json` 包含 ID 列表；至少一个 `compile/round-*.json`；H1/H2 与诊断完整；仅在 repair 时要求修复产物；`final.java` 与接受代码一致。任一步缺失都必须将该实例判为失败，不能以最终代码已生成或 `run-summary.json` 声称完成来代替。
