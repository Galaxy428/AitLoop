# 按签名与注释的词频余弦相似度排序参考函数，再筛选实际调用了推荐 API 的函数。
# 提示词不展示目标函数签名；生成函数体后由程序使用原签名组装完整函数。
import os
import json
import time
import re  # 提前导入re模块，避免运行时报错
import ast
import io
import tokenize
import textwrap
from openai import OpenAI
from typing import List, Dict, Optional, Tuple
from collections import Counter
import math

# -------------------------- 配置参数 --------------------------
# 大模型API配置（DeepSeek）
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = "..."
MODEL = "..."

# 文件路径（修改：更换为新的推荐API文件路径）
RECOMMENDATIONS_JSON = "/.../llm_reranked_apis_HF.json"
HUMAN_EVO_JSON = "/.../HumanEvo/HumanEvo/HumanEvo_Python.json"  # 函数元数据
OUTPUT_JSONL = "/.../results__deepv4__api__recommend_generation.jsonl"  # 输出结果

PROMPT_DEBUG_DIR = "/.../"
TESTBED_ROOT = "/.../HumanEvo/evaluation/testbed_py_projects"

# 其他配置
MAX_RETRY = 3  # API调用失败重试次数
RETRY_DELAY = 2  # 重试延迟（秒）

# prompt 里展示推荐 API / 相似函数源码的截断长度（避免 prompt 过长导致注意力分散）
SOURCE_CODE_TRUNCATE = 1800     # 如需展示推荐 API 源码，可调整下一行配置
API_SOURCE_WITH_CODE_TOP_N = 0  # 0 表示不提供推荐 API 源码
SIMILAR_FUNCTION_SOURCE_TRUNCATE = 2600
MAX_EXTRA_CONTEXT_CHARS = 8000


# 推荐 API 上下文：从 llm_reranked_apis 里取前 TOP_K 个喂给大模型
TOP_K = 15  

# 用于找相似函数：每个 instance_id 对应一个 {instance_id}.json
TRAIN_DATASET_DIR = "/.../get_train_dataset_HF_internal_imports"

# 对训练函数按“函数签名 + 注释”的余弦相似度排序，取前 N 个作为候选池
SIMILAR_FUNCTION_CANDIDATES = 30

# 最终写入 prompt 的相似函数条数
SIMILAR_FUNCTION_CONTEXT_MAX = 4

# extra_context 中相似函数源码展示：默认开启
INCLUDE_SIMILAR_FUNCTION_SOURCE_CODE = True

# -------------------------- 初始化客户端 --------------------------
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=BASE_URL
)

# -------------------------- 数据加载函数 --------------------------
def load_human_evo_data() -> Dict[str, Dict]:
    """加载HumanEvo_Python.json，返回 {instance_id: 函数元数据} 映射"""
    with open(HUMAN_EVO_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 构建instance_id到函数信息的映射
    instance_map = {}
    for item in data:
        instance_id = item.get("instance_id")
        if not instance_id:
            continue
        # 提取必要字段
        instance_map[instance_id] = {
            "func_name": item.get("func_name", ""),
            "docstring_brief": item.get("docstring_brief", ""),
            "docstring_detail": item.get("docstring_detail", ""),
            "file_path": item.get("file_path", ""),
            "repo": item.get("repo", ""),
            "version": item.get("version", ""),
            "start_line": item.get("start_line", ""),
            "end_line": item.get("end_line", ""),
            "dependency_level": item.get("dependency_level", ""),
        }
    print(f"已加载HumanEvo数据，共 {len(instance_map)} 个有效实例")
    return instance_map

def load_recommendations() -> Dict[str, List[Dict]]:
    """加载recommend_apis.json，返回 {instance_id: llm_reranked_apis} 映射"""
    with open(RECOMMENDATIONS_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 构建instance_id到推荐API的映射
    recommend_map = {}
    for item in data:
        instance_id = item.get("instance_id")
        if not instance_id:
            continue
        if isinstance(item.get("llm_reranked_apis"), list):
            recommend_map[instance_id] = item.get("llm_reranked_apis", [])
        else:
            recommend_map[instance_id] = []
    print(f"已加载推荐API数据，共 {len(recommend_map)} 个有效实例")
    return recommend_map


def _tokenize_text(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]+", text.lower())


def _cosine_similarity(a_tokens: List[str], b_tokens: List[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    a = Counter(a_tokens)
    b = Counter(b_tokens)
    dot = 0.0
    for k, v in a.items():
        if k in b:
            dot += v * b[k]
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _get_api_id(api: Dict) -> Optional[str]:
    if not isinstance(api, dict):
        return None
    api_id = api.get("api_id")
    if isinstance(api_id, str) and api_id:
        return api_id
    return None


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _repo_testbed_dir(func_info: Dict) -> str:
    repo = str(func_info.get("repo", "") or "").replace("/", "__")
    version = str(func_info.get("version", "") or "").strip()
    return f"{repo}__{version}" if repo and version else repo


def _find_target_function_node(tree: ast.AST, func_info: Dict) -> Optional[ast.AST]:
    """利用函数名与行号定位目标；若行号在回滚版本中偏移，则优先按名称定位。"""
    target_name = extract_simple_func_name(str(func_info.get("func_name", "")))
    start_line = _safe_int(func_info.get("start_line"))
    matches = [node for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == target_name]
    if not matches:
        return None
    if start_line > 0:
        return min(matches, key=lambda node: abs(node.lineno - start_line))
    return matches[0] if len(matches) == 1 else None


def build_target_file_context(func_info: Dict) -> str:
    """返回目标函数所在文件的原始代码，删除目标函数的声明和实现体。
    """
    file_path = str(func_info.get("file_path", "") or "")
    repo_dir = _repo_testbed_dir(func_info)
    if not file_path or not repo_dir:
        return ""

    target_path = os.path.join(TESTBED_ROOT, repo_dir, file_path)
    try:
        with open(target_path, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError:
        return ""

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # 无法准确定位时，避免将目标函数实现体泄漏到 prompt。
        return ""

    lines = source.splitlines(keepends=True)
    node = _find_target_function_node(tree, func_info)
    marker = "# <TARGET_FUNCTION_TO_IMPLEMENT>\n"

    if node is None:
        # 回滚后尚无目标函数声明时，不误删原始代码，仅插入占位标记。
        start_line = _safe_int(func_info.get("start_line"))
        if start_line > 0:
            index = min(len(lines), max(0, start_line - 1))
            lines.insert(index, marker)
            return "".join(lines)
        return source

    # 函数装饰器也一并移除，不泄露目标函数的签名。
    decorator_lines = [d.lineno for d in node.decorator_list]
    start_line = min([node.lineno] + decorator_lines)
    end_line = getattr(node, "end_lineno", node.lineno)
    indent = re.match(r"^\s*", lines[start_line - 1]).group(0)
    lines[start_line - 1:end_line] = [indent + marker]
    return "".join(lines)


def _api_source_code(api: Dict) -> str:
    return (
        api.get("api_single_function_source_code")
        or api.get("api_class_function_source_code")
        or api.get("api_class_variable_source_code")
        or ""
    )


def _format_source_for_prompt(source_code: str, rank: int) -> str:
    if rank > API_SOURCE_WITH_CODE_TOP_N:
        return ""
    code = _clean_source_code_for_prompt(source_code)
    if len(code) > SOURCE_CODE_TRUNCATE:
        return code[:SOURCE_CODE_TRUNCATE].rstrip() + "\n...[source truncated]"
    return code

def load_train_functions_for_instance(instance_id: str) -> List[Dict]:
    if not instance_id:
        return []
    path = os.path.join(TRAIN_DATASET_DIR, f"{instance_id}.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def build_overlap_context(
    instance_id: str,
    func_name: str,
    docstring: str,
    recommended_apis: List[Dict],
    func_info: Optional[Dict] = None,
) -> Tuple[str, List[Dict]]:
    """按文本相似度排序参考函数，然后保留调用过推荐 API 的函数。

    不计算上下文匹配分数；API 重叠只是布尔过滤条件，不加到相似度分数中。
    func_name 仅在程序内部用于选取相似函数，不传给生成模型。
    """
    recommended_api_ids = {aid for api in recommended_apis
                           if (aid := _get_api_id(api)) is not None}
    if not recommended_api_ids:
        return "", []

    train_functions = load_train_functions_for_instance(instance_id)
    target_tokens = _tokenize_text(f"{func_name}\n{docstring}")
    if not train_functions or not target_tokens:
        return "", []

    scored: List[Tuple[float, int]] = []
    for index, fn in enumerate(train_functions):
        if not isinstance(fn, dict):
            continue
        cand_text = f"{fn.get('function_signature', '')}\n{fn.get('docstring', '')}"
        similarity = _cosine_similarity(target_tokens, _tokenize_text(cand_text))
        scored.append((similarity, index))

    # 先排序、取候选池，再检查是否调用过推荐 API；重叠数不参与排序。
    scored.sort(key=lambda item: item[0], reverse=True)
    contexts: List[Dict] = []
    seen_funcs = set()
    for similarity, index in scored[:SIMILAR_FUNCTION_CANDIDATES]:
        fn = train_functions[index]
        used_api_ids = {aid for api in fn.get("source_code_apis", [])
                        if (aid := _get_api_id(api)) is not None} if isinstance(fn.get("source_code_apis"), list) else set()
        if not (used_api_ids & recommended_api_ids):
            continue

        fn_key = (fn.get("file_path", ""), fn.get("function_signature", ""))
        if fn_key in seen_funcs:
            continue
        source_code = fn.get("source_code", "")
        if not isinstance(source_code, str) or not source_code.strip():
            continue

        contexts.append({
            "similarity": similarity,
            "source_code": source_code,
            "function_signature": fn.get("function_signature", ""),
            "file_path": fn.get("file_path", ""),
        })
        seen_funcs.add(fn_key)
        if len(contexts) >= SIMILAR_FUNCTION_CONTEXT_MAX:
            break

    if not contexts or not INCLUDE_SIMILAR_FUNCTION_SOURCE_CODE:
        return "", contexts

    # 提示词中仅展示相似函数源码，不附带相似度、文件路径或独立签名。
    code_blocks = []
    for c in contexts:
        source = _clean_source_code_for_prompt(c["source_code"])
        if len(source) > SIMILAR_FUNCTION_SOURCE_TRUNCATE:
            source = source[:SIMILAR_FUNCTION_SOURCE_TRUNCATE].rstrip() + "\n...[similar source truncated]"
        if source:
            code_blocks.append(source)
    extra_context = "\n\n".join(code_blocks)
    if len(extra_context) > MAX_EXTRA_CONTEXT_CHARS:
        extra_context = extra_context[:MAX_EXTRA_CONTEXT_CHARS].rstrip() + "\n...[extra context truncated]"
    return extra_context, contexts

# -------------------------- 工具函数 --------------------------
def extract_simple_func_name(func_def: str) -> str:
    """从func_name的def语句中提取简单函数名（如def xxx(...)->xxx 提取为xxx）"""
    if not func_def or not re.match(r"^(?:async\s+)?def\s+", func_def.strip()):
        return "未知函数"
    # 匹配def后的函数名
    match = re.match(r"^(?:async\s+)?def\s+([a-zA-Z0-9_]+)", func_def.strip())
    return match.group(1) if match else "未知函数"


def _clean_source_code_for_prompt(code: str) -> str:
    if not isinstance(code, str) or not code:
        return ""
    s = code.replace("\r\n", "\n").replace("\r", "\n")
    s = textwrap.dedent(s)

    if hasattr(ast, "unparse"):
        try:
            tree = ast.parse(s)

            def _is_docstring_expr(node: ast.AST) -> bool:
                if not isinstance(node, ast.Expr):
                    return False
                v = node.value
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    return True
                if isinstance(v, ast.Str):
                    return True
                return False

            class _RemoveDocstrings(ast.NodeTransformer):
                def visit_Module(self, node: ast.Module) -> ast.AST:
                    self.generic_visit(node)
                    if node.body and _is_docstring_expr(node.body[0]):
                        node.body = node.body[1:]
                    return node

                def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
                    self.generic_visit(node)
                    if node.body and _is_docstring_expr(node.body[0]):
                        node.body = node.body[1:]
                    return node

                def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
                    self.generic_visit(node)
                    if node.body and _is_docstring_expr(node.body[0]):
                        node.body = node.body[1:]
                    return node

                def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
                    self.generic_visit(node)
                    if node.body and _is_docstring_expr(node.body[0]):
                        node.body = node.body[1:]
                    return node

            tree = _RemoveDocstrings().visit(tree)
            ast.fix_missing_locations(tree)
            s = ast.unparse(tree)
        except Exception:
            pass

    try:
        tok = tokenize.generate_tokens(io.StringIO(s).readline)
        out = []
        for t in tok:
            if t.type == tokenize.COMMENT:
                continue
            out.append(t)
        s = tokenize.untokenize(out)
    except Exception:
        pass

    s = "\n".join(line.rstrip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip("\n ")

# -------------------------- API格式化函数 --------------------------
def format_recommend_apis(recommend_apis: List[Dict], func_info: Optional[Dict] = None) -> str:
    """只格式化推荐 API 已有信息，不计算或展示上下文匹配分数。"""
    if not recommend_apis:
        return "无推荐 API"

    api_texts = []
    for rank, api in enumerate(recommend_apis, start=1):
        if "api_single_function_signature" in api:
            typ = "独立函数"
            signature = api.get("api_single_function_signature", "")
            package = api.get("api_single_function_package", "")
            belong_class = ""
            parents = []
        elif "api_class_function_signature" in api:
            typ = "类方法"
            signature = api.get("api_class_function_signature", "")
            package = api.get("api_class_function_package", "")
            belong_class = api.get("api_class_function_belong_class", "")
            parents = api.get("api_class_function_direct_parents", [])
        elif "api_class_variable_signature" in api:
            typ = "类成员变量"
            signature = api.get("api_class_variable_signature", "")
            package = api.get("api_class_variable_package", "")
            belong_class = api.get("api_class_variable_belong_class", "")
            parents = api.get("api_class_variable_direct_parents", [])
        else:
            continue

        lines = [f"{rank}. 【{typ}】", f"  签名：{signature}", f"  所属包：{package}"]
        if belong_class:
            lines.append(f"  所属类：{belong_class}")
        if parents:
            lines.append(f"  父类：{', '.join(parents)}")
        source = _format_source_for_prompt(_api_source_code(api), rank)
        if source:
            lines.append(f"  源码：{source}")
        api_texts.append("\n".join(lines))

    return "\n\n".join(api_texts) if api_texts else "无推荐 API"

# -------------------------- 大模型调用函数 --------------------------

def build_generation_prompt(
    func_name: str,
    docstring: str,
    recommend_apis_str: str,
    file_path: str = "",
    target_context: str = "",
    extra_context: str = "",
) -> str:
    return f"""请根据功能描述和目标文件中的待补全位置，实现 Python 目标函数的函数体。

1. 功能描述：
{docstring}

2. 目标函数所在文件路径：{file_path}

3. 目标文件源码（已移除目标函数的声明及实现体，并用占位标记表示位置）：
{target_context if target_context else "无"}

4. 推荐 API（仅作为参考，不要求全部使用）：
{recommend_apis_str}

5. 相似函数的源代码示例（仅在调用方式适用时参考）：
{extra_context if extra_context else "无"}

生成要求：
- 只输出待补全函数的函数体语句，不要输出 def/async def 声明、函数签名、装饰器、Markdown 或解释。
- 根据功能描述、目标文件已存在的符号及推荐 API 完成实现，不必强制调用推荐 API。
- 可参考相似函数的 API 调用方式，但不要直接复制不适用的逻辑。
- 保持 Python 缩进与语法正确，输出的函数体应能放入目标函数定义中。
""".strip()

def _strip_code_fences(text: str) -> str:
    code = (text or "").strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        code = fence.group(1).strip()
    return code.replace("```python", "").replace("```", "").strip()


def _compose_function(func_name: str, model_output: str) -> str:
    """模型只输出函数体，使用本地保存的真实签名组装完整函数（签名不进入 prompt）。"""
    signature = textwrap.dedent((func_name or "").strip())
    if not re.match(r"^(?:async\s+)?def\s+", signature):
        raise ValueError("任务缺少有效的函数签名，无法组装目标函数")
    if not signature.rstrip().endswith(":"):
        signature += ":"
    body = textwrap.dedent(_strip_code_fences(model_output)).strip()
    if not body:
        raise ValueError("模型未输出函数体")
    if re.match(r"^(?:async\s+)?def\s+", body):
        raise ValueError("模型输出了完整函数而非函数体")
    result = signature + "\n" + textwrap.indent(body, "    ") + "\n"
    return result


def call_deepseek_generate_code(
    func_name: str,
    docstring: str,
    recommend_apis_str: str,
    file_path: str = "",
    target_context: str = "",
    extra_context: str = "",
) -> Optional[str]:
    prompt = build_generation_prompt(
        func_name, docstring, recommend_apis_str,
        file_path=file_path, target_context=target_context, extra_context=extra_context,
    )

    for retry in range(MAX_RETRY):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "你是专业 Python 开发者。只输出目标函数的函数体，不输出函数声明。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                timeout=60,
            )
            body_text = response.choices[0].message.content or ""
            return _compose_function(func_name, body_text)
        except Exception as exc:
            print(f"代码生成或函数体组装失败（第{retry + 1}/{MAX_RETRY}次）：{exc}")
        if retry < MAX_RETRY - 1:
            time.sleep(RETRY_DELAY)
    return None

# -------------------------- 主函数 --------------------------
def main():
    # 加载数据
    human_evo_map = load_human_evo_data()
    recommend_map = load_recommendations()

    # 确保输出目录存在
    output_dir = os.path.dirname(OUTPUT_JSONL)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if PROMPT_DEBUG_DIR and not os.path.exists(PROMPT_DEBUG_DIR):
        os.makedirs(PROMPT_DEBUG_DIR, exist_ok=True)

    # 处理每个实例
    total_instances = len(human_evo_map)
    success_count = 0

    # 以写入模式打开JSONL文件（覆盖原有内容）
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for idx, (instance_id, func_info) in enumerate(human_evo_map.items(), 1):
            print(f"\n处理实例 {idx}/{total_instances}（instance_id: {instance_id}）")

            # 检查是否有推荐API
            recommend_apis_all = recommend_map.get(instance_id, [])
            recommend_apis = recommend_apis_all[:TOP_K] if isinstance(recommend_apis_all, list) else []
            if not recommend_apis:
                print(f"  无推荐API，直接让大模型生成代码")

            # 提取函数信息
            func_name = func_info["func_name"]
            doc_brief = func_info["docstring_brief"]
            doc_detail = func_info["docstring_detail"]
            file_path = func_info.get("file_path", "")
            docstring = f"{doc_brief}\n{doc_detail}".strip()  # 合并文档
            target_context = build_target_file_context(func_info)

            # 推荐API
            recommend_apis_str = format_recommend_apis(recommend_apis, func_info=func_info)

            extra_context, _ = build_overlap_context(
                instance_id,
                func_name,
                docstring,
                recommend_apis,
                func_info=func_info,
            )

            if idx <= 201:
                prompt_text = build_generation_prompt(
                    func_name,
                    docstring,
                    recommend_apis_str,
                    file_path=file_path,
                    target_context=target_context,
                    extra_context=extra_context,
                )
                
                try:
                    with open(
                        os.path.join(PROMPT_DEBUG_DIR, f"{idx}__{instance_id}.txt"),
                        "w",
                        encoding="utf-8",
                    ) as pf:
                        pf.write(prompt_text)
                except Exception as e:
                    print(f"保存prompt失败: {e}")

            # 调用大模型生成代码
            generated_code = call_deepseek_generate_code(
                func_name,
                docstring,
                recommend_apis_str,
                file_path=file_path,
                target_context=target_context,
                extra_context=extra_context,
            )

            if generated_code:
                success_count += 1
                result = {
                    "instance_id": instance_id,
                    "code": generated_code
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                print("  代码生成成功")
            else:
                result = {
                    "instance_id": instance_id,
                    "code": "API调用失败，未生成代码"
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                print("  代码生成失败")

            # 避免API调用过于频繁
            time.sleep(1)

    print(f"\n处理完成！共处理 {total_instances} 个实例，成功生成 {success_count} 个代码")
    print(f"结果保存至：{OUTPUT_JSONL}")

if __name__ == "__main__":
    main()
