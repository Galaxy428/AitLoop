# Java API 索引契约

## 规范目录与复用判定

所有写入入口都只能使用仓库内的规范目录：

```text
.codex/java-api-completion/index/
├── api_metadata.sqlite3
├── api_vectors.faiss
└── last_update.json
```

进入索引阶段时先读取 `last_update.json` 并确认 SQLite、FAISS 同时存在。处理规则固定如下：

1. 已存在索引只有在 Git HEAD、目标文件、目标签名和 CodeSage 指纹匹配时才能复用；不匹配时扫描当前仓库重建规范目录。
2. `java_api_search.py` 始终显式传入 `--state-dir .codex/java-api-completion/index`。H1、H2 和相似方法始终读取同目录的 `api_metadata.sqlite3`。
3. 运行目录只保存本次召回、重排、生成和反馈产物，不保存第二套 SQLite/FAISS。

检索形式为：

```bash
python scripts/java_api_search.py \
  --repo "$PWD" \
  --state-dir .codex/java-api-completion/index \
  --query-json .codex/java-api-completion/controller/query.json \
  --top-k 50 \
  --model-path /absolute/java/codesage/final_model
```

## 通用构建

通用构建与 `api_recommendation_approach_java` 保持同一语义：

1. 调用 Skill 自带的原始 `ApiLibraryExtractor` JavaParser 后端提取核心 Java 文件中的方法、构造器和字段，排除测试、构建、生成代码与依赖目录。
2. 在完整提取阶段分配 `api_id`。随后仅删除路径等于目标文件且规范化签名等于目标签名的精确目标 API；不能删除其他文件的同名方法。
3. 从目标文件 package 推断项目前缀：package 至少三段时取前三段，否则取整个 package。只保留此前缀下的普通或 static import。
4. 保留与目标文件至少共享一个完全相同项目内部 import 的全部候选文件。阈值固定为 1，不限制文件数量；目标没有内部 import 时结果为空。
5. 使用同一套原始 `InternalCallExtractor`、自动发现的源码根和仓库现有 jar classpath 提取内部调用。通过 `caller_api_key` 和 `callee_api_key` 精确映射完整 API 库；一个 caller 内同一 `api_id` 只保存一次。若依赖尚未构建，应先按仓库原生方式准备 Maven/Gradle classpath，不能静默退回名称猜测。
6. API 频率是调用它的不同 caller 数量。HF2 只包含 `frequency >= 2` 的 API。CodeSage 向量文本为 API 源码的空白规范化形式。

SQLite 保存所有非目标 API 及调用边；FAISS 只保存 HF2 API。索引 manifest 必须记录 Git HEAD、目标、固定阈值 1、模型指纹、完整/HF 数量、解析错误和输入哈希。

通用构建的输出必须写入 `.codex/java-api-completion/index`，且不得读取外部预计算 API、调用关系或 HF2 JSON。
