"""Java compiler-feedback prompts."""

import json

COMPILE_SYSTEM = """Repair the supplied generated Java target method using the compilation diagnostics, target contract, and non-target static context. Return the complete corrected Java method without Markdown or explanatory prose. Imports and helper members may be included only when required by the method. Compilation success alone does not establish functional correctness. Do not request hidden tests or a reference implementation."""


def build_compile_prompt(code, instance, context, result):
    return json.dumps({
        "target_signature": instance.get("func_name", ""),
        "file_path": instance.get("file_path", ""),
        "docstring": instance.get("docstring_detail") or instance.get("docstring_brief", ""),
        "static_context": context,
        "current_code": code,
        "compilation": {key: result.get(key) for key in ("command", "returncode", "stdout", "stderr", "kind")},
        "test_output_provided": False,
        "reference_target_body_provided": False,
    }, ensure_ascii=False, indent=2)