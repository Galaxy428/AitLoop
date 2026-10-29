# 结构化补全任务协议

在修改代码前，将自然语言需求和必要澄清结果写入：

```text
<repository>/.codex/python-api-completion/runs/<task-id>/task.json
```

Codex 负责理解意图和生成字段；`scripts/validate_task.py` 只做确定性验证，不自行猜测用户意图。

## 字段定义

```json
{
  "schema_version": 1,
  "task_id": "20260905T120000Z-add-cache",
  "repository": "/absolute/repository/path",
  "repository_state": {
    "head": "abc123...",
    "branch": "main",
    "dirty_paths": []
  },
  "language": "python",
  "task": {
    "request": "为加载器增加本地缓存",
    "summary": "在不改变公开签名的情况下缓存加载结果",
    "assumptions": ["缓存仅在当前进程内有效"],
    "clarifications": []
  },
  "target_files": ["src/cache.py"],
  "target_symbols": [
    {
      "path": "src/cache.py",
      "qualified_name": "load_cache",
      "signature": "def load_cache(key: str) -> bytes",
      "kind": "module_function",
      "owner_class": "",
      "start_line": 42,
      "end_line": 58
    }
  ],
  "allowed_scope": {
    "paths": ["src/cache.py", "tests/test_cache.py"],
    "allow_new_files": true
  },
  "constraints": ["保持公开签名", "不得引入新运行时依赖"],
  "validation_commands": [
    {
      "command": "python -m pytest tests/test_cache.py -q",
      "required": true,
      "timeout_seconds": 300
    }
  ],
  "context_budget": {
    "max_tokens": 24000,
    "target": 9000,
    "related": 5000,
    "api": 7000,
    "tests": 3000
  },
  "retrieval": {
    "query": {
      "func_name": "def load_cache(key: str) -> bytes",
      "docstring_brief": "从本地缓存读取指定键对应的字节内容",
      "docstring_detail": "返回缓存中与 key 对应的原始字节；键不存在时保持仓库既有异常约定。",
      "text": "def load_cache(key: str) -> bytes\n\n从本地缓存读取指定键对应的字节内容\n\n返回缓存中与 key 对应的原始字节；键不存在时保持仓库既有异常约定。",
      "sha256": "4136ee6216c7fd1be6dee48251fbb098f7d70d450b0af86da13076b033cd5b88"
    },
    "model_path": "",
    "min_usage_frequency": 2,
    "recall_top_k": 50,
    "rerank_top_k": 30
  },
  "feedback": {
    "compile_rounds": 3,
    "api_rounds": 1,
    "tfidf": {
      "top_k": 20,
      "full_source_top_k": 5
    }
  },
  "max_repair_rounds": 3,
  "artifacts": {
    "run_dir": ".codex/python-api-completion/runs/20260905T120000Z-add-cache"
  }
}
```

## 生成规则

- `task_id`：UTC 时间戳加简短 slug。同一次断点续跑复用 ID；需求变化时创建新 ID。
- `repository`：解析后的 Git 工作树绝对根目录，不能指向其父目录。
- `repository_state`：结构化任务定稿时观测到的 HEAD、分支和 dirty paths，用于写入前检测并发变化；它不是回滚目标。
- `task.request`：尽量保留用户原话；`summary` 是可验证的行为目标。
- `task.assumptions`：只记录不会实质改变需求的合理假设。
- `task.clarifications`：记录已经向用户提出并得到回答的问题。会改变接口、作用域、依赖或验收方式的歧义必须先澄清。
- `target_files`：当前判断的目标 Python 文件；定位前可以为空，索引与目标分析后必须补全并重新验证。
- `target_symbols`：目标符号的文件、限定名和签名。控制器提供 `start_line`/`end_line` 时必须原样保留。普通编辑模式按行区间与 AST 节点重叠定位，不能只取第一个同名函数；控制器声明 `location_policy=context_hint` 时，行号只用于选择附近源码，base commit 中无重叠函数或无目标文件都不是错误。新符号使用预期签名。
- `controller/target.json.output_mode`：`standalone_function` 表示最终完整函数只写入运行目录的 `final.py`，禁止修改项目源码；字段缺失时沿用普通仓库编辑模式。
- `allowed_scope.paths`：唯一允许修改或创建的路径集合。目录用结尾 `/` 表示。
- `constraints`：用户明确约束和仓库中发现的兼容性约束。
- `validation_commands`：使用仓库原生测试/检查命令；至少有一项 `required=true`。
- `context_budget`：四类预算之和必须等于 `max_tokens`，超预算时按工作流规定裁剪。
- `retrieval.query`：`text` 必须严格等于 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`，`sha256` 是该文本 UTF-8 字节的 SHA-256。禁止模型概括、去重或改写字段；受控实验直接使用控制器生成的 query JSON。
- `retrieval.model_path`：填写运行机器上的微调 CodeSage `final_model` 绝对路径；示例留空，避免把开发机器路径固化进 Skill。`min_usage_frequency` 固定为 2，低频 API 只进 SQLite、不进 FAISS；重排保留完整 CodeSage top 30 顺序。
- `feedback`：编译反馈默认 3 轮，API 反馈默认 1 轮。H1 使用 `tfidf.top_k=20`、`tfidf.full_source_top_k=5`；前者必须为正整数，后者必须为 0 到 top_k 的整数。旧 `feedback.nicad` 配置不再接受，需明确迁移为 TF-IDF，不静默解释旧克隆参数。
- `max_repair_rounds`：范围为 0–5，默认 3。
- `artifacts.run_dir`：仓库相对路径，不能包含 `..`。

## 澄清边界

以下信息缺失且会改变实现时才暂停询问：

- 目标行为存在两个以上不兼容解释；
- 公开接口、兼容版本或依赖策略不明确；
- 多个目标文件/符号同样可能且选择会改变结果；
- 没有可验证的验收标准；
- 必须扩大用户给出的修改范围。

能从仓库只读信息可靠确定的内容直接填入任务，不重复询问。

## 验证

```bash
python skills/python-repo-api-completion-v4/scripts/validate_task.py \
  .codex/python-api-completion/runs/<task-id>/task.json
```

验证成功时输出规范化 JSON；失败时一次列出所有结构问题并返回非零状态。
