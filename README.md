# An API-in-the-Loop Framework for Agentic Project-Specific Code Completion

本项目实现 **AitLoop**，一个面向项目特定代码补全的 API 闭环框架，支持 **Python** 和 **Java**。框架利用仓库内部 API、目标代码上下文和反馈信息，引导大语言模型生成符合项目需求的函数或方法，并通过编译反馈与 API 使用诊断逐步改进补全结果。

## 核心流程

```text
仓库 API 提取与筛选 → CodeSage 检索 → LLM 重排 → 上下文构建与代码生成
                                                        ↓
最终补全结果 ← API 诊断与按需修复 ← H1/H2 证据收集 ← 编译反馈与修复
```

- **API 提取与筛选**：解析项目源码，结合内部导入关系与调用频率筛选相关 API。
- **API 检索与重排**：使用 CodeSage 进行语义检索，并由大语言模型重排候选 API。
- **上下文增强生成**：结合推荐 API 元信息、目标文件上下文及相似函数生成代码。
- **编译反馈**：根据 Python 编译检查或 Java 项目编译诊断修复候选代码。
- **API 反馈**：通过 H1（TF-IDF 检索相关 API 实现）与 H2（调用解析、API 定义及仓库用例）提供证据，诊断并修复 API 使用问题。

## 项目结构

```text
.
├── AitLoop_Python/          # Python 实验流水线
├── AitLoop_Java/            # Java 实验流水线
├── AitLoop_Python_Skill/    # 面向真实 Python 仓库的智能体 Skill
└── AitLoop_Java_Skill/      # 面向真实 Java 仓库的智能体 Skill
```

两个实验目录均包含以下模块：

| 模块 | 功能 |
| --- | --- |
| `api_filtering/` | 训练数据处理、源码 API 提取与筛选 |
| `api_retrieval/` | 基于 InfoNCE 的 CodeSage 检索模型训练与评估 |
| `api_generation/` | API 推荐重排与代码补全生成 |
| `compiler_feedback/` | 编译检查与反馈修复 |
| `api_feedback/` | H1/H2 证据收集、API 诊断与修复 |

两个 Skill 目录提供任务约束、仓库 API 索引、检索与反馈辅助脚本、参考文档及测试，便于智能体在真实仓库中执行完整补全流程。

## 使用说明

1. 准备目标仓库或实验数据、CodeSage 模型及所需 checkpoint，并配置大语言模型服务。
2. 根据所用脚本准备依赖。模型训练与向量检索涉及 PyTorch、Transformers、FAISS 等；Java 流程还需要 JDK、JavaParser 及目标项目的构建工具。
3. 运行实验时，按上述流程依次执行对应语言目录中的脚本，并配置数据路径、模型路径、服务地址和输出目录。部分训练脚本保留了占位路径及外部模块依赖，运行前需补齐相应资源。
4. 使用智能体 Skill 时，按对应说明准备任务与索引，并执行检索、生成、编译反馈和 API 反馈：
   - [Python Skill 使用说明](AitLoop_Python_Skill/SKILL.md)
   - [Java Skill 使用说明](AitLoop_Java_Skill/SKILL.md)

编译检查用于发现语法或构建问题；补全结果的功能正确性仍需结合目标项目的测试验证。
