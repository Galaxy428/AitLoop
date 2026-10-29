# Python API 索引规范

索引只有一个写入入口：扫描当前仓库构建完整 SQLite 与 HF2 FAISS。检索统一使用 `python_api_index.py`。

## 通用构建入口

```bash
python scripts/build_repository_api_index.py \
  --repo /abs/repo \
  --target-file package/target.py \
  --target-signature 'def target(value)' \
  --min-frequency 2
```

`build_repository_api_index.py` 不依赖 HumanEvo 数据、实例 ID、补丁或外部 API JSON。它按以下流程工作：

1. 从当前 Git 工作树枚举核心 Python 文件，排除测试、文档、构建产物、环境目录和缓存。
2. 对所有核心文件运行 AST 提取，覆盖模块函数、异步函数、类方法、异步方法、类变量、构造阶段实例变量和空类。API 在首次提取时获得基于仓库相对路径、限定名、类型和同名序号的稳定 `api_id`；完整 API 元数据进入 SQLite。
3. 从目标文件提取项目内部 import。模块是否属于项目由仓库 Python 模块索引判断，并支持 `src`、`lib`、`python` 源码根和相对导入。
4. 计算其他非测试 Python 文件与目标文件内部 import 字符串集合的交集，保留全部至少重叠 1 个内部 import 的文件；不提高阈值，也不限制候选文件数量。目标没有内部 import 时结果为空。
5. 只分析最终重叠文件中的函数和方法。每个调用者函数对同一 API 最多贡献一次频率；频率定义为这些函数中解析到该 `api_id` 的函数数，而不是全仓调用点数量。
6. `frequency >= 2` 的 API 构成默认高频库并使用 CodeSage 编码进入 FAISS；完整 API 库仍全部保留在 SQLite，供 H1/H2 和定义查询使用。
7. 目标相对文件内与目标签名同名的函数或方法在写入 SQLite、调用边和 FAISS 前删除，避免把待补全实现作为检索候选。

构建结果同时保存：

```text
.codex/python-api-completion/index/api_metadata.sqlite3
.codex/python-api-completion/index/api_vectors.faiss
.codex/python-api-completion/index/import_overlap_selection.json
.codex/python-api-completion/index/last_update.json
```

`import_overlap_selection.json` 记录目标内部 import、固定阈值 1、入选文件和各自重叠数，便于审计。

## CodeSage、状态与检索

生产 checkpoint 没有机器相关默认路径。调用时必须通过 `--model-path` 或 `CODESAGE_MODEL_PATH` 指定本机的微调 CodeSage `final_model` 目录。

- API 向量输入为实现源码折叠空白后的文本。
- 查询严格为 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`；三个字段、最终文本和 SHA-256 一并写入 query JSON，检索脚本会拒绝被改写的内容。
- 向量为归一化 float32；FAISS 使用 `IndexFlatIP` 和 `IndexIDMap2`。
- SQLite 的模型指纹与当前 CodeSage 不一致时拒绝检索。
- `deterministic-test` 只允许测试使用。

```bash
python scripts/python_api_index.py status --repo /abs/repo
python scripts/python_api_index.py search --repo /abs/repo \
  --query-json /abs/repo/.codex/python-api-completion/controller/query.json \
  --top-k 50
```

索引的 `index_origin` 固定为 `repository-import-overlap-build`。
