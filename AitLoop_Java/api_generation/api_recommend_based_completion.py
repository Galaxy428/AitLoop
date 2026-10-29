#!/usr/bin/env python3
"""Generate HumanEvo Java methods using the aligned Python rich-context route.

Recommended API source code is intentionally excluded. The prompt contains
Top15 reranked API metadata, the complete target file with the target method
removed, and up to four similar methods whose API IDs overlap the recommendations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TESTBED_ROOTS: Tuple[Path, ...] = ()
BASE_URL = ""
MODEL = ""
TOP_K = 15
SIMILAR_FUNCTION_CANDIDATES = 30
SIMILAR_FUNCTION_CONTEXT_MAX = 4
SIMILAR_FUNCTION_SOURCE_TRUNCATE = 2600
MAX_EXTRA_CONTEXT_CHARS = 8000
MAX_RETRY = 3
RETRY_DELAY = 2


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return result
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict) and isinstance(row.get("instance_id"), str):
                result[row["instance_id"]] = row
    return result


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]+", (text or "").lower())


def cosine_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    if not left or not right:
        return 0.0
    a, b = Counter(left), Counter(right)
    dot = sum(value * b.get(token, 0) for token, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def safe_int(value: Any) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def simple_method_name(signature: str) -> str:
    text = re.sub(r"@[A-Za-z_$][\w$]*(?:\s*\([^)]*\))?", " ", signature or "")
    matches = re.findall(r"([A-Za-z_$][\w$]*)\s*\(", text)
    return matches[-1] if matches else "unknownMethod"


def api_id(api: Mapping[str, Any]) -> str:
    value = api.get("api_id")
    return value if isinstance(value, str) else ""


def api_prefix(api: Mapping[str, Any]) -> Tuple[str, str]:
    if "api_class_function_signature" in api:
        return "api_class_function", "class_method"
    if "api_class_variable_signature" in api:
        return "api_class_variable", "class_field"
    if "api_single_function_signature" in api:
        return "api_single_function", "function"
    return "", "unknown"


def api_value(api: Mapping[str, Any], suffix: str) -> Any:
    prefix, _ = api_prefix(api)
    return api.get(prefix + "_" + suffix, "") if prefix else ""


def mask_java_noncode(source: str) -> str:
    """Replace comments and string/char literal contents while preserving offsets/newlines."""
    chars = list(source)
    index = 0
    state = "code"
    while index < len(chars):
        char = chars[index]
        nxt = chars[index + 1] if index + 1 < len(chars) else ""
        if state == "code":
            if char == "/" and nxt == "/":
                chars[index] = chars[index + 1] = " "
                state = "line_comment"
                index += 2
                continue
            if char == "/" and nxt == "*":
                chars[index] = chars[index + 1] = " "
                state = "block_comment"
                index += 2
                continue
            if char == '"':
                chars[index] = " "
                state = "string"
                index += 1
                continue
            if char == "'":
                chars[index] = " "
                state = "char"
                index += 1
                continue
        elif state == "line_comment":
            if char == "\n":
                state = "code"
            else:
                chars[index] = " "
        elif state == "block_comment":
            if char == "*" and nxt == "/":
                chars[index] = chars[index + 1] = " "
                state = "code"
                index += 2
                continue
            if char != "\n":
                chars[index] = " "
        elif state in {"string", "char"}:
            quote = '"' if state == "string" else "'"
            if char == "\\":
                chars[index] = " "
                if index + 1 < len(chars) and chars[index + 1] != "\n":
                    chars[index + 1] = " "
                    index += 2
                    continue
            elif char == quote:
                chars[index] = " "
                state = "code"
            elif char != "\n":
                chars[index] = " "
        index += 1
    return "".join(chars)


def brace_pairs(masked: str) -> Dict[int, int]:
    stack: List[int] = []
    pairs: Dict[int, int] = {}
    for index, char in enumerate(masked):
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            opening = stack.pop()
            pairs[opening] = index
    return pairs


def line_start_offsets(source: str) -> List[int]:
    offsets = [0]
    for match in re.finditer("\n", source):
        offsets.append(match.end())
    return offsets


def line_to_offset(offsets: Sequence[int], line_number: int, source_length: int) -> int:
    if line_number <= 0:
        return 0
    index = min(line_number - 1, len(offsets) - 1)
    return min(offsets[index], source_length)


CLASS_PATTERN = re.compile(
    r"\b(class|interface|enum|record)\s+([A-Za-z_$][\w$]*)(?:\s*<[^>{;]*>)?([^{};]*)\{",
    re.MULTILINE,
)


def enclosing_classes(source: str, target_offset: int) -> List[str]:
    masked = mask_java_noncode(source)
    pairs = brace_pairs(masked)
    classes: List[Tuple[int, int, str]] = []
    for match in CLASS_PATTERN.finditer(masked):
        opening = match.end() - 1
        closing = pairs.get(opening)
        if closing is None or not (opening < target_offset < closing):
            continue
        declaration = re.sub(r"\s+", " ", source[match.start() : opening].strip())
        classes.append((opening, closing, declaration))
    classes.sort(key=lambda item: item[0], reverse=True)
    return [item[2] for item in classes]


CONTROL_NAMES = {"if", "for", "while", "switch", "catch", "synchronized", "try", "do", "else", "new"}


def method_signatures(source: str, target_start: int, target_end: int, limit: int = 24) -> List[str]:
    masked = mask_java_noncode(source)
    offsets = line_start_offsets(source)
    target_offset = line_to_offset(offsets, target_start, len(source))
    pairs = brace_pairs(masked)
    containing_classes = []
    for match in CLASS_PATTERN.finditer(masked):
        opening = match.end() - 1
        closing = pairs.get(opening)
        if closing is not None and opening < target_offset < closing:
            containing_classes.append((opening, closing))
    if not containing_classes:
        return []
    class_open, class_close = max(containing_classes, key=lambda pair: pair[0])

    signatures: List[str] = []
    statement_start = class_open + 1
    depth = 1
    index = class_open + 1
    while index < class_close:
        char = masked[index]
        if char == "{":
            if depth == 1:
                header = source[statement_start:index].strip()
                compact = re.sub(r"\s+", " ", header)
                name_matches = re.findall(r"([A-Za-z_$][\w$]*)\s*\(", compact)
                name = name_matches[-1] if name_matches else ""
                if name and name not in CONTROL_NAMES and len(compact) <= 1000:
                    start_line = source.count("\n", 0, statement_start) + 1
                    end_line = source.count("\n", 0, index) + 1
                    if end_line < target_start or start_line > target_end:
                        signatures.append(compact + " {")
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 1:
                statement_start = index + 1
        elif char == ";" and depth == 1:
            statement_start = index + 1
        index += 1
    return signatures[:limit]


def visible_imports(source: str, limit: int = 80) -> List[str]:
    masked = mask_java_noncode(source)
    result = []
    pattern = re.compile(r"^\s*(?:package|import)\s+(?:static\s+)?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$*][\w$*]*)*\s*;", re.MULTILINE)
    for match in pattern.finditer(masked):
        statement = source[match.start() : match.end()].strip()
        if statement not in result:
            result.append(statement)
    return result[:limit]


def repository_directory(info: Mapping[str, Any]) -> str:
    repo = str(info.get("repo", "") or "").replace("/", "__")
    version = str(info.get("version", "") or "").strip()
    return f"{repo}__{version}" if repo and version else repo


def resolve_target_file(info: Mapping[str, Any], roots: Optional[Sequence[Path]] = None) -> Optional[Path]:
    roots = TESTBED_ROOTS if roots is None else roots
    file_path = Path(str(info.get("file_path", "") or ""))
    repo_dir = repository_directory(info)
    candidates = []
    for root in roots:
        candidates.append(root / repo_dir / file_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def numbered_snippet(lines: Sequence[str], start: int, end: int) -> str:
    start, end = max(1, start), min(len(lines), end)
    if start > end:
        return ""
    return "\n".join(f"{number}: {lines[number - 1].rstrip()}" for number in range(start, end + 1))


def build_target_file_context(info: Mapping[str, Any], roots: Optional[Sequence[Path]] = None) -> str:
    path = resolve_target_file(info, TESTBED_ROOTS if roots is None else roots)
    if path is None:
        return ""
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines(keepends=True)
    start = safe_int(info.get("start_line"))
    end = safe_int(info.get("end_line"))
    marker = "// <TARGET_METHOD_TO_IMPLEMENT>\n"

    if 1 <= start <= len(lines) and start <= end <= len(lines):
        target_name = simple_method_name(str(info.get("func_name", "")))
        target_source = "".join(lines[start - 1 : end])
        if target_name == "unknownMethod" or re.search(
            rf"\b{re.escape(target_name)}\s*\(", mask_java_noncode(target_source)
        ):
            indent = re.match(r"^\s*", lines[start - 1]).group(0)
            lines[start - 1 : end] = [indent + marker]
            return "".join(lines)

    if start > 0:
        index = min(len(lines), max(0, start - 1))
        indent = re.match(r"^\s*", lines[index]).group(0) if index < len(lines) else ""
        lines.insert(index, indent + marker)
        return "".join(lines)
    return source


def format_recommended_apis(apis: Sequence[Mapping[str, Any]], info: Mapping[str, Any]) -> str:
    if not apis:
        return "No recommended APIs are available for this instance."
    blocks = []
    for rank, api in enumerate(apis, start=1):
        prefix, kind = api_prefix(api)
        parents = api.get(prefix + "_direct_parents", []) if prefix else []
        block = [
            f"{rank}. api_id={api_id(api)}; kind={kind}",
            f"   signature: {api_value(api, 'signature')}",
            f"   owner: {api_value(api, 'belong_class') or 'N/A'}; parents: {', '.join(str(item) for item in parents or []) or 'N/A'}",
            f"   package: {api_value(api, 'package')}",
            "   source: intentionally not included",
        ]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def clean_similar_source(source: str) -> str:
    text = (source or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"(?m)//.*$", "", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_similar_context(
    instance_id: str,
    info: Mapping[str, Any],
    recommended_apis: Sequence[Mapping[str, Any]],
    train_dir: Optional[Path] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    selected_ids = {api_id(api) for api in recommended_apis if api_id(api)}
    if not selected_ids:
        return "", []
    if train_dir is None:
        raise ValueError("train_dir is required")
    path = train_dir / f"{instance_id}.json"
    if not path.exists():
        return "", []
    try:
        candidates = read_json(path)
    except Exception:
        return "", []
    target_tokens = tokenize_text(f"{info.get('func_name', '')}\n{info.get('docstring_brief', '')}\n{info.get('docstring_detail', '')}")
    scored = []
    for index, candidate in enumerate(candidates if isinstance(candidates, list) else []):
        if not isinstance(candidate, dict):
            continue
        semantic = cosine_similarity(target_tokens, tokenize_text(f"{candidate.get('function_signature', '')}\n{candidate.get('docstring', '')}"))
        scored.append((semantic, index))
    scored.sort(key=lambda item: item[0], reverse=True)
    contexts = []
    seen = set()
    for semantic, index in scored[:SIMILAR_FUNCTION_CANDIDATES]:
        candidate = candidates[index]
        used_ids = {
            api_id(item)
            for item in candidate.get("source_code_apis", [])
            if isinstance(item, Mapping) and api_id(item)
        }
        if not (used_ids & selected_ids):
            continue
        key = (candidate.get("file_path", ""), candidate.get("function_signature", ""))
        source = clean_similar_source(str(candidate.get("source_code", "") or ""))
        if key in seen or not source:
            continue
        seen.add(key)
        contexts.append(
            {
                "similarity": semantic,
                "function_signature": candidate.get("function_signature", ""),
                "file_path": candidate.get("file_path", ""),
                "source_code": source,
            }
        )
        if len(contexts) >= SIMILAR_FUNCTION_CONTEXT_MAX:
            break
    blocks = []
    for context in contexts:
        source = context["source_code"]
        if len(source) > SIMILAR_FUNCTION_SOURCE_TRUNCATE:
            source = source[:SIMILAR_FUNCTION_SOURCE_TRUNCATE] + "\n...[similar source truncated]"
        blocks.append(source)
    text = "\n\n".join(blocks)
    return (text if len(text) <= MAX_EXTRA_CONTEXT_CHARS else text[:MAX_EXTRA_CONTEXT_CHARS] + "\n...[extra context truncated]"), contexts


def build_generation_prompt(
    info: Mapping[str, Any], recommended_text: str, target_context: str, similar_context: str
) -> str:
    signature = str(info.get("func_name", "") or "")
    method_name = simple_method_name(signature)
    docstring = f"{info.get('docstring_brief', '')}\n{info.get('docstring_detail', '')}".strip()
    return f"""Implement one Java method from the evidence below.

1. Exact target declaration: {signature}
   Simple method name: {method_name}

2. Repository metadata:
repository: {info.get('repo', '')}
version: {info.get('version', '')}
dependency_level: {info.get('dependency_level', '')}
file_path: {info.get('file_path', '')}

3. Required behavior:
{docstring}

4. Target-file context (the target method body is omitted):
{target_context or 'Unavailable'}

5. Reranked Top{TOP_K} API metadata (candidate evidence, not a mandatory-use list; API source code is not provided):
{recommended_text}

6. Similar-method evidence:
{similar_context or 'None'}

Before writing code, internally verify inputs/outputs and boundary cases; visible imports and symbols; Java receiver, overload, static/instance binding and arguments; return/state/exception contracts; and whether each candidate API is actually relevant. Do not print that reasoning.

Output requirements:
- Output only one complete Java method implementation, without Markdown fences or explanation.
- Preserve the exact target declaration, including modifiers, generic parameters, return type, parameters, throws clause, and annotations when present.
- The method must be directly replaceable in the target class; do not output the surrounding class.
- Prefer target behavior and repository context over recommendations. Use zero to three recommended APIs only when justified.
- Do not invent imports, classes, methods, fields, overloads, or dependencies unsupported by the evidence.
- Respect Java syntax, checked exceptions, null/empty behavior, generics, return type, state mutation, and project style.
- Similar methods are evidence for call shape and control flow, not code to copy blindly.
""".strip()


def strip_code_fences(text: str) -> str:
    code = (text or "").strip()
    match = re.search(r"```(?:java)?\s*(.*?)```", code, re.I | re.S)
    if match:
        code = match.group(1).strip()
    return code.replace("```java", "").replace("```", "").strip()


def balanced_java_delimiters(code: str) -> bool:
    masked = mask_java_noncode(code)
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: List[str] = []
    for char in masked:
        if char in pairs:
            stack.append(char)
        elif char in pairs.values():
            if not stack or pairs[stack.pop()] != char:
                return False
    return not stack


def valid_generated_method(code: str, signature: str) -> Tuple[bool, str]:
    if not code.strip():
        return False, "empty"
    if "```" in code:
        return False, "markdown_fence"
    method_name = simple_method_name(signature)
    if method_name != "unknownMethod" and not re.search(rf"\b{re.escape(method_name)}\s*\(", mask_java_noncode(code)):
        return False, "target_method_name_missing"
    if not balanced_java_delimiters(code):
        return False, "unbalanced_delimiters"
    if "{" not in mask_java_noncode(code):
        return False, "method_body_missing"
    return True, "ok"


def generate_code(client: Any, info: Mapping[str, Any], prompt: str) -> Optional[str]:
    for retry in range(MAX_RETRY):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert Java maintainer. Return one directly replaceable Java method and no explanation.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                timeout=90,
            )
            code = strip_code_fences(response.choices[0].message.content or "")
            valid, reason = valid_generated_method(code, str(info.get("func_name", "") or ""))
            if valid:
                return code
            print(f"  Generated Java method validation failed ({retry + 1}/{MAX_RETRY}): {reason}")
        except Exception as exc:
            print(f"  Model call failed ({retry + 1}/{MAX_RETRY}): {exc}")
        if retry + 1 < MAX_RETRY:
            time.sleep(RETRY_DELAY * (2**retry))
    return None


def load_humanevo(path: Path) -> List[Dict[str, Any]]:
    return [item for item in read_json(path) if isinstance(item, dict) and isinstance(item.get("instance_id"), str)]


def load_recommendations(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    result = {}
    for item in read_json(path):
        if not isinstance(item, dict) or not isinstance(item.get("instance_id"), str):
            continue
        apis = item.get("llm_reranked_apis", [])
        result[item["instance_id"]] = [dict(api) for api in apis if isinstance(api, Mapping)] if isinstance(apis, list) else []
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Java rich-context generation aligned with the Python judge-v1 route.")
    parser.add_argument("--recommendations", type=Path, required=True)
    parser.add_argument("--humanevo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--testbed-root", type=Path, action="append", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate prompts without calling the model or writing JSONL.")
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    args = parser.parse_args()

    global TESTBED_ROOTS, MODEL, BASE_URL
    TESTBED_ROOTS = tuple(args.testbed_root)
    MODEL = args.model
    BASE_URL = args.base_url

    humanevo = load_humanevo(args.humanevo)
    recommendations = load_recommendations(args.recommendations)
    if args.limit > 0:
        humanevo = humanevo[: args.limit]
    covered = sum(bool(recommendations.get(item["instance_id"])) for item in humanevo)
    print(f"Selected HumanEvo Java instances: {len(humanevo)}; with reranked APIs: {covered}; without: {len(humanevo) - covered}")

    previous = {} if args.no_resume or args.dry_run else load_jsonl(args.output)
    results = dict(previous)
    if not args.dry_run:
        api_key = os.environ.get("LLM_API_KEY", "")
        if not api_key:
            raise SystemExit("Set LLM_API_KEY before generation, or use --dry-run.")
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=BASE_URL)
        args.prompt_dir.mkdir(parents=True, exist_ok=True)
    else:
        client = None

    for index, info in enumerate(humanevo, start=1):
        instance_id = info["instance_id"]
        if not args.dry_run and instance_id in results and str(results[instance_id].get("code", "")).strip():
            print(f"[{index}/{len(humanevo)}] {instance_id}: resume existing code")
            continue
        top_apis = recommendations.get(instance_id, [])[:TOP_K]
        target_context = build_target_file_context(info)
        recommended_text = format_recommended_apis(top_apis, info)
        similar_context, similar_methods = build_similar_context(instance_id, info, top_apis, args.train_dir)
        prompt = build_generation_prompt(info, recommended_text, target_context, similar_context)
        print(
            f"[{index}/{len(humanevo)}] {instance_id}: APIs={len(top_apis)}, "
            f"similar_methods={len(similar_methods)}, target_context_chars={len(target_context)}, prompt_chars={len(prompt)}"
        )
        if args.dry_run:
            valid_prompt = "source: intentionally not included" in prompt or not top_apis
            if not valid_prompt:
                raise RuntimeError("Recommended API source exclusion marker is missing.")
            continue
        (args.prompt_dir / f"{index}__{instance_id}.txt").write_text(prompt, encoding="utf-8")
        code = generate_code(client, info, prompt)
        results[instance_id] = {
            "instance_id": instance_id,
            "code": code or "",
            "generation_metadata": {
                "recommended_api_count": len(top_apis),
                "similar_method_count": len(similar_methods),
                "target_context_available": bool(target_context),
                "model": MODEL,
                "prompt_version": "java_richcontext_no_api_source_v1",
                "status": "generated" if code else "generation_failed",
            },
        }
        ordered = [results[item["instance_id"]] for item in humanevo if item["instance_id"] in results]
        atomic_write_jsonl(args.output, ordered)
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)
    if args.dry_run:
        print("Dry-run complete: prompts built without API calls or JSONL writes.")
    else:
        generated = sum(bool(str(row.get("code", "")).strip()) for row in results.values())
        print(f"Generation complete: {generated}/{len(humanevo)} non-empty methods. Output: {args.output}")


if __name__ == "__main__":
    main()
