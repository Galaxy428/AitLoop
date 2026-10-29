---
name: python-repo-api-completion-v4
description: 为 Python Git 仓库构建实例目标相关的完整 API SQLite 与 HF2 CodeSage/FAISS 索引，并强制执行 API 召回、重排、代码生成、编译反馈和 H1/H2 API 反馈的完整流水线。适用于真实仓库中的函数补全或修复。
---

# Python 仓库 API 补全

把自然语言需求转化为范围明确、可恢复、可验证的真实仓库修改。始终以用户当前工作树为基线，不回滚仓库，不覆盖无关改动。

## 一、理解需求并形成任务

1. 只读检查仓库根目录、约束文件、相关源码、原生测试入口和 `git status --short`。
2. 理解用户想得到的外部行为、目标对象、输入输出、兼容性和验收标准。
3. 只有歧义会改变行为、公开接口、修改范围、依赖或验收方式时，才进行多轮澄清；能从仓库可靠确定的内容直接填写。
4. 完整阅读 [references/task-schema.md](references/task-schema.md)，生成 `<repo>/.codex/python-api-completion/runs/<task-id>/task.json`。若存在控制器文件 `controller/target.json`，目标文件、签名和 `start_line`/`end_line` 必须原样复制到 `target_symbols`。普通仓库编辑任务用该区间区分同名 AST 函数；若控制器声明 `location_policy=context_hint`，该区间可能来自补丁后的源码，只能用于选择附近上下文，不能要求 base commit 中必须存在重叠函数。
5. 运行 `scripts/validate_task.py`。定位目标后补全 `target_files`、`target_symbols` 和 `allowed_scope`，再次验证。

不得在任务尚未明确时开始生成代码。CodeSage 查询文本只能是 `func_name + "\n\n" + docstring_brief + "\n\n" + docstring_detail`。不得概括、改写、去重或自行拼接查询；受控实验必须直接读取控制器生成的 `.codex/python-api-completion/controller/query.json`，并把该文件原样传给检索脚本。仓库路径、文件、类、import、约束和测试信息只用于定位、重排和生成，绝不混入向量查询。

## 二、建立或验证 API 索引

建立或复用索引前，完整阅读 [references/indexing.md](references/indexing.md)。

`scripts/build_repository_api_index.py` 是唯一写入入口。它从当前 Git 工作树提取带稳定 `api_id` 的完整 API 库，只保留与目标文件至少共享一个内部 import 的文件，再按每个函数去重后的 `api_id` 出现频率构建 HF2 和 FAISS。不提高重叠阈值，不限制候选文件数量，也不从外部 API JSON 导入索引。

先运行 `scripts/python_api_index.py status --repo "$PWD"`。已有索引只有在 `faiss_status=ready`、Git HEAD、目标文件、目标函数和 CodeSage 指纹均匹配时才能复用；否则运行通用入口重建。生产中只能使用用户指定的微调 CodeSage checkpoint 或兼容 checkpoint，不得静默换用测试编码器。

索引依赖、checkpoint 或 FAISS 缺失时，完成安全的只读定位并报告阻塞；不要安装依赖或改用其他模型，除非用户授权。

## 三、召回、重排、上下文和初始补丁

执行前完整阅读 [references/workflow.md](references/workflow.md)。

1. 使用 `python_api_index.py search --query-json .codex/python-api-completion/controller/query.json --top-k 50`，用控制器提供的精确查询和 FAISS 召回 top 50；把包含原样 query 对象的结果保存为 `codesage-top50.json`。
2. 使用 `scripts/prompt_protocols.py` 的 judge-v1 工程协议构造 LLM 重排提示词：候选去重，展示 top 30 的文档和截断源码，按 task ID 确定性打乱，并要求输出完整 top 30 顺序；失败时保留 CodeSage 原顺序。
3. 取重排 top 15。目标上下文使用完整目标文件并删除目标函数。相似函数先按签名和文档语义相似度取前 30，再保留至少调用一个推荐 API 的最多 4 个函数；API 重叠只作布尔筛选，不参与相似度分数。
4. 使用 rich-context-no-api-source 初始生成协议：推荐 API 只展示类型、签名、类、包、频率和 docstring，不展示其实现源码；相似函数上下文可展示源码。
5. 生成模型只返回一个同名完整目标函数。先校验 AST、签名、装饰器和允许范围，再形成候选；若控制器声明 `output_mode=standalone_function`，最终结果只保存为运行目录中的 `final.py`，不得写入项目源码。

LLM 重排、生成、诊断、修复是独立请求。每次把所需上下文显式写进提示词，不假设模型共享对话历史；每次都必须保存 prompt、原始 response 和解析结果。

## 强制执行与失败规则

本 Skill 不允许跳步，也不允许在缺少阶段证据时直接写最终实现。必须依次完成：精确查询召回 → 重排 → 上下文构建 → 初始生成 → 真实编译检查 → H1/H2 取证 → API 诊断 → 条件修复 → 最终候选。某一步失败时应停止并报告该步骤，不能把部分流程伪装成成功。`standalone_function` 模式的成功条件是完整流水线产物与独立 `final.py`，不是目标函数已写回仓库。

每次运行必须只创建一个 `runs/<task-id>`，并严格保存 [references/workflow.md](references/workflow.md) 中的必需产物。诊断为 `repair` 时，修复 prompt、原始 response 和解析结果也是必需产物；诊断为 `retain` 时不得伪造修复阶段。受控实验控制器会在接受结果前逐项检查这些文件、JSON 结构以及精确查询哈希；任一缺失或查询不一致，整个实例必须记为失败。

## 四、编译反馈

1. 用 `scripts/compile_check.py` 运行 `python -m py_compile`：当前仓库能定位目标时，把候选函数替换进临时文件副本；目标函数或文件在 base commit 中不存在时，直接编译独立候选文件。两种方式都不得修改真实项目源码。
2. 只根据 `py_compile` 退出码判断编译是否通过：为 0 时保留候选，不调用模型；非 0 时用 `build_compile_feedback_prompt` 发送当前候选、目标静态上下文和真实编译诊断。超时、源文件定位或环境异常单独报告，不伪造成编译错误。
3. 不限定为语法修复：允许按需调整实现、控制流、算法和 API 选择。仍须满足用户需求、公开调用契约和 `allowed_scope`，不把编译通过等同于功能正确。
4. 新候选再次执行真实编译；不检查候选的函数数量、函数名或是否含 import、额外类/函数，不触发 `replacement_contract`。AST 只用于定位原文件中的替换区域，不判定候选是否合格。失败版本不能覆盖上一版可编译候选。

编译反馈与 API 反馈分别保存产物和输入哈希。用户要求分阶段运行或自行测试时，在编译产物交付后停止；不自动测试、解析日志或更新失败集。恢复 API 阶段时显式读取用户确认的编译后代码及处理范围，不能退回初始生成代码。

## 五、H1/H2 API 反馈

1. 用 `scripts/tfidf_evidence.py` 收集 H1：查询为目标签名、功能描述和当前候选代码，检索 SQLite 全部非目标 API，默认 top 20；诊断只展示前 5 个完整 API 源码。使用 `feedback.tfidf` 配置，不使用 NiCad、jscpd 或其他克隆检测工具。
2. 用 `scripts/api_evidence.py` 收集 H2：从候选代码提取调用形状，解析到 SQLite API 定义，并附仓库中非目标调用示例。
3. 用 `build_api_diagnosis_prompt` 发起全新的诊断请求。TF-IDF 排名只是候选信号，不是行为等价证明；采用适度宽松、有具体证据支撑的 H1/H2 筛选，核对语义、receiver、参数、返回、状态、副作用、异常和边界，并输出精确行区间及 `H1A*` 等证据引用。
4. `decision=retain` 时保留代码。`decision=repair` 时按诊断引用筛选证据，再用 `build_api_repair_prompt` 发起另一个全新的修复请求；修复模型只看到原代码、结构化诊断和选中证据。
5. 修复必须是同名完整函数，只能处理已诊断行和问题。保存 API 阶段候选，不自动启动新一轮编译反馈或测试回滚；后续验证属于独立的验证步骤。

响应 JSON 解析失败时最多发起一次仅修正格式的请求，不改变原含义。没有可靠证据时保留候选，不为凑 API 调用而修改。

## 六、应用、测试和交付

1. 普通仓库编辑任务写入前重新比较记录的 HEAD/dirty paths，避免覆盖并发变化。`output_mode=standalone_function` 时跳过项目写入，只保存 `runs/<task-id>/final.py`。
2. 只在 `allowed_scope.paths` 内应用最终候选。扩大范围、添加依赖或改变公开接口必须先获得用户授权。
3. 每轮仅局部修复，最多 `max_repair_rounds`；同一错误指纹连续两轮、达到上限、依赖缺失或需要越权时停止并报告。
4. API 反馈结束后按用户约定运行 `validation_commands` 和仓库原生测试；用户明确自行测试时只交付候选与命令，不代为执行。除非用户明确要求，不把最终测试输出反向输入反馈模型。
5. 运行 `git diff --check`，输出相对任务基线的代码 diff、实际命令与退出码、测试结果、artifact 目录、索引版本和未解决风险。

每阶段把输入/输出哈希、提示词、模型返回、命令和状态保存到 `artifacts.run_dir`。断点续跑前必须验证输入哈希仍一致。
