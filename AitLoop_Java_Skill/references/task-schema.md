# 结构化补全任务协议

在修改代码前，将自然语言需求和必要澄清结果写入：

```text
<repository>/.codex/java-api-completion/runs/<task-id>/task.json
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
  "language": "java",
  "task": {
    "request": "补全缓存加载方法",
    "summary": "在不改变公开签名的情况下返回缓存内容",
    "assumptions": ["缓存仅在当前进程内有效"],
    "clarifications": []
  },
  "target_files": ["src/main/java/p/Cache.java"],
  "target_symbols": [
    {
      "path": "src/main/java/p/Cache.java",
      "qualified_name": "p.Cache.loadCache",
      "signature": "public byte[] loadCache(String key)",
      "kind": "method",
      "owner_class": "p.Cache",
      "start_line": 42,
      "end_line": 58,
      "location_policy": "context_hint",
      "output_mode": "standalone_method"
    }
  ],
  "allowed_scope": {
    "paths": ["src/main/java/p/Cache.java"],
    "allow_new_files": false
  },
  "constraints": ["保持公开签名", "不得引入新运行时依赖"],
  "validation_commands": [
    {
      "command": "mvn -q -DskipTests compile",
      "required": true,
      "timeout_seconds": 600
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
      "func_name": "public byte[] loadCache(String key)",
      "docstring_brief": "从本地缓存读取指定键对应的字节内容",
      "docstring_detail": "返回缓存中与 key 对应的原始字节；键不存在时保持仓库既有异常约定。",
      "text": "public byte[] loadCache(String key)\n\n从本地缓存读取指定键对应的字节内容\n\n返回缓存中与 key 对应的原始字节；键不存在时保持仓库既有异常约定。",
      "sha256": "该 text 的 UTF-8 SHA-256"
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
    "run_dir": ".codex/java-api-completion/runs/20260905T120000Z-add-cache"
  }
}
```

## 生成规则

- `task_id`：UTC 时间戳加简短 slug。同一次断点续跑复用 ID；需求变化时创建新 ID。
- `repository`：解析后的 Git 工作树绝对根目录，不能指向其父目录。
- `repository_state`：结构化任务定稿时观测到的 HEAD、分支和 dirty paths，用于写入前检测并发变化；它不是回滚目标。
- `task.request`：尽量保留用户原话；`summary` 是可验证的行为目标。
- `target_files`：当前判断的目标 Java 文件；定位前可以为空，索引与目标分析后必须补全并重新验证。
- `target_symbols`：必须使用 `path` 保存目标文件，且原样复制控制器提供的签名、`start_line`、`end_line`、`location_policy` 和 `output_mode`。兼容性字段 `file_path` 可以额外存在，但不能代替 `path`。`context_hint` 表示行号仅用于选择附近基线源码，目标在 base commit 中不存在不是错误。
- `controller/target.json.output_mode=standalone_method` 时，最终完整方法只写入运行目录 `final.java`，禁止修改项目源码。
- `allowed_scope.paths`：唯一允许修改或创建的路径集合。目录用结尾 `/` 表示。
- `validation_commands`：使用仓库原生 Maven/Gradle 编译命令；至少有一项 `required=true`。目标不存在时仍保留该配置，但实际编译阶段执行独立 JavaParser 解析。
- `context_budget`：四类预算之和必须等于 `max_tokens`。
- `retrieval.query`：受控实验必须把 `controller/query.json` 的五个字段逐字段原样复制到此处，禁止使用旧的 `method_signature`/`method_description` 二字段结构。`text` 必须严格等于 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`，`sha256` 是该文本 UTF-8 字节的 SHA-256；禁止概括、去重或改写。
- `retrieval.model_path`：填写运行机器上的 Java 微调 CodeSage `final_model` 绝对路径；示例留空，避免把开发机器路径固化进 Skill。`min_usage_frequency` 固定为 2，`recall_top_k` 固定为 50。
- 重排向 judge 展示 CodeSage top 30，并保留 judge 返回的完整 30 项顺序；`rerank_top_k` 固定为 30。
- `feedback`：编译反馈最多 3 轮，API 反馈 1 轮。H1 使用 `tfidf.top_k=20`、`tfidf.full_source_top_k=5`。
- `artifacts.run_dir`：仓库相对路径，不能包含 `..`。

## 验证

```bash
python skills/java-repo-api-completion-v4/scripts/validate_task.py \
  .codex/java-api-completion/runs/<task-id>/task.json
```

验证成功时输出规范化 JSON；失败时一次列出所有结构问题并返回非零状态。
