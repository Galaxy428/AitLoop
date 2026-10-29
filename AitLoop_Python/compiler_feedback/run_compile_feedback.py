"""Compile-only repair. No tests, test-log parsing, or failure-set updates."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence

def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    os.replace(temporary, path)


PROMPT_VERSION = "standalone-compiler-only-v2"


SYSTEM_PROMPT = """Repair the supplied generated Python target function using the
compilation diagnostics, target contract and non-target static context.
You may change the implementation, control flow, algorithm and API choices as
needed to produce a suitable replacement. Edits are not restricted to syntax.
Compilation success alone does not establish functional correctness.
Do not request or infer hidden test outputs or a reference implementation.
Return the complete corrected candidate code without Markdown or explanatory prose.
Imports and helper functions/classes are allowed; there is no single-function
structure requirement. This code replaces the supplied candidate at the same
location in the module; no other project files are changed by this stage.
""".strip()


def build_prompt(code, instance, context, result):
    return json.dumps({
        "target_signature": instance["func_name"],
        "file_path": instance["file_path"],
        "docstring": instance.get("docstring_detail") or instance.get("docstring_brief", ""),
        "static_context": context,
        "current_code": code,
        "compilation": {k: result.get(k) for k in
                        ("command", "returncode", "stdout", "stderr", "kind")},
        "test_output_provided": False,
        "reference_target_body_provided": False,
    }, ensure_ascii=False, indent=2)


def strip_code_fences(text: str) -> str:
    value = str(text or "").strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", value, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return value.replace("```python", "").replace("```", "").strip()


class FeedbackLLMClient:
    """Small OpenAI-compatible client with retry and environment-only secrets."""

    def __init__(
        self,
        model: str,
        base_url: str,
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        disable_thinking: bool = False,
    ) -> None:
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Environment variable LLM_API_KEY must contain the model API key")
        try:
            from openai import OpenAI
        except ImportError:  # pragma: no cover - depends on server environment
            OpenAI = None  # type: ignore[assignment,misc]
        self.client = OpenAI(api_key=api_key, base_url=base_url) if OpenAI else None
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.disable_thinking = disable_thinking

    def _stdlib_complete(self, messages: List[Dict[str, str]]) -> str:
        """Call an OpenAI-compatible endpoint without third-party packages."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code} from model endpoint: {body}") from exc
        parsed = json.loads(body)
        content = parsed["choices"][0]["message"]["content"]
        return str(content or "").strip()

    def complete(self, prompt: str, system_prompt: str) -> str:
        last_error: Optional[Exception] = None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        for attempt in range(1, self.max_retries + 1):
            try:
                extra_body: Dict[str, Any] = {}
                if self.reasoning_effort:
                    extra_body["reasoning_effort"] = self.reasoning_effort
                if self.disable_thinking:
                    extra_body["thinking"] = {"type": "disabled"}
                if self.client is None:
                    content = self._stdlib_complete(messages)
                else:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.temperature,
                        timeout=self.timeout,
                        **(  # type: ignore[arg-type]
                            {"max_tokens": self.max_tokens}
                            if self.max_tokens is not None
                            else {}
                        ),
                        **(  # type: ignore[arg-type]
                            {"extra_body": extra_body} if extra_body else {}
                        ),
                    )
                    content = str(response.choices[0].message.content or "").strip()
                if not content:
                    raise RuntimeError("empty model response")
                return content
            except Exception as exc:  # pragma: no cover - external endpoint
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
        raise RuntimeError(f"Feedback model call failed after {self.max_retries} attempts: {last_error}")


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def records(path):
    text = Path(path).read_text(encoding="utf-8")
    value = json.loads(text) if text.lstrip().startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ValueError(f"Expected a record list: {path}")
    ids = [x.get("instance_id") for x in value]
    if any(not isinstance(x, str) or not re.fullmatch(r"[\w.-]+", x) for x in ids):
        raise ValueError(f"Invalid instance IDs: {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate instance IDs: {path}")
    return value


def environment_name(instance):
    name = instance["repo"].replace("/", "__") + "__" + str(instance["version"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Invalid environment name: {name}")
    return name


def load_template(instance, source_root):
    """Rebuild the evaluation module in isolation, without running any tests."""
    path = PurePosixPath(instance["file_path"])
    if path.is_absolute() or ".." in path.parts or "\\" in str(path):
        raise ValueError("Target path must be repository-relative")
    commit = instance.get("base_commit", "")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("An exact base_commit is required for the target template")
    repo = Path(source_root) / environment_name(instance)
    subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"], cwd=repo,
                   capture_output=True, timeout=60, check=True)
    result = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo,
                            capture_output=True, timeout=60)
    if not instance.get("patch", "").strip():
        raise ValueError("The instance patch is required to rebuild the evaluation template")
    # Git applies only the selected module; test patches and other project files
    # are never materialized. The reference target is removed before model input.
    with tempfile.TemporaryDirectory(prefix="compile-template-") as work:
        target = Path(work) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if result.returncode == 0:
            target.write_bytes(result.stdout)
        subprocess.run(["git", "apply", "--whitespace=nowarn", "--include=" + str(path), "-"],
                       cwd=work, input=instance["patch"], text=True,
                       capture_output=True, timeout=60, check=True)
        return target.read_text(encoding="utf-8")


def target_span(source, instance):
    match = re.search(r"([A-Za-z_]\w*)\s*\(", instance["func_name"])
    if not match:
        raise ValueError("Cannot identify target name from func_name")
    start, end = int(instance["start_line"]), int(instance["end_line"])
    named = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == match.group(1)]
    candidates = [n for n in named if n.lineno == start]
    if not candidates:
        candidates = [n for n in named if start <= n.lineno <= n.end_lineno <= end]
    if not candidates and len(named) == 1:
        candidates = named
    if len(candidates) != 1:
        raise ValueError("Rebuilt evaluation target range is missing or ambiguous")
    node = candidates[0]
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return first, node.end_lineno, node.col_offset, node.name


def prepare_template(instance, source_root):
    """Resolve stale metadata locally; never edit the dataset itself."""
    try:
        source = load_template(instance, source_root)
        target_span(source, instance)
        return dict(instance), source
    except (ValueError, SyntaxError, subprocess.CalledProcessError, FileNotFoundError) as original_error:
        stats = subprocess.run(["git", "apply", "--numstat", "-z", "-"],
                               input=instance.get("patch", "").encode(), capture_output=True,
                               timeout=60, check=True).stdout
        candidates = []
        for record in stats.split(b"\0"):
            if not record:
                continue
            path = record.split(b"\t", 2)[2].decode("utf-8")
            parts = PurePosixPath(path).parts
            if not path.endswith(".py") or any(x in ("test", "tests") or x.startswith("test_") for x in parts):
                continue
            if path == instance["file_path"]:
                continue
            resolved = {**instance, "file_path": path}
            try:
                source = load_template(resolved, source_root)
                target_span(source, resolved)
                candidates.append((resolved, source))
            except (ValueError, SyntaxError, subprocess.CalledProcessError, FileNotFoundError):
                continue
        if len(candidates) != 1:
            raise ValueError(f"Cannot uniquely resolve target from instance patch: {original_error}") from original_error
        return candidates[0]


def static_context(source, span):
    first, last, indent, name = span
    lines = source.splitlines()
    return {
        "target_name": name, "target_indent": indent,
        "source_before_target": "\n".join(lines[max(0, first - 21):first - 1]),
        "source_after_target": "\n".join(lines[last:last + 20]),
        "target_body_omitted": True,
    }


def render_candidate(source, span, code):
    first, last, indent, _ = span
    lines = source.splitlines(keepends=True)
    replacement = textwrap.indent(textwrap.dedent(code).strip("\n"), " " * indent)
    return "".join(lines[:first - 1]) + replacement + "\n" + "".join(lines[last:])


def compile_candidate(source, span, code, python, timeout, work_dir):
    started = time.monotonic()
    target = Path(work_dir) / "candidate.py"
    target.write_text(render_candidate(source, span, code), encoding="utf-8")
    command = [str(python), "-m", "py_compile", str(target)]
    try:
        done = subprocess.run(command, cwd=work_dir, capture_output=True,
                              text=True, errors="replace", timeout=timeout)
        result = {"passed": done.returncode == 0, "returncode": done.returncode,
                  "stdout": done.stdout[-12000:], "stderr": done.stderr[-12000:],
                  "kind": "compile"}
    except subprocess.TimeoutExpired:
        result = {"passed": False, "returncode": None, "stdout": "",
                  "stderr": "Compilation timed out", "kind": "timeout"}
    result.update(command=command, duration_seconds=time.monotonic() - started)
    return result


def repair_instance(instance, original, source, python, args, client_factory):
    span = target_span(source, instance)
    trace = {"instance_id": instance["instance_id"], "original_code_sha256": sha(original),
             "template_sha256": sha(source), "started_at": timestamp(),
             "rounds": [], "test_invoked": False, "gold_target_body_sent": False}
    started = time.monotonic()
    code = original
    with tempfile.TemporaryDirectory(prefix="compile-feedback-") as work:
        check = lambda value: compile_candidate(source, span, value, python, args.compile_timeout, work)
        result = check(code)
        trace["initial_compile"] = result
        client = None
        for index in range(1, args.max_rounds + 1):
            if result["passed"]:
                break
            if result["kind"] == "timeout":
                raise RuntimeError("Compiler timed out; fix the environment before retrying")
            if client is None:
                client = client_factory()
            prompt = build_prompt(code, instance, static_context(source, span), result)
            response = client.complete(prompt, SYSTEM_PROMPT)
            revised = strip_code_fences(response)
            detail = {"round": index, "code_before": code, "compile_before": result,
                      "prompt": prompt, "response": response, "code_after": revised}
            if not revised.strip() or revised == code:
                detail["stopped_without_new_code"] = True
                trace["rounds"].append(detail)
                break
            code = revised
            result = check(code)
            detail["compile_after"] = result
            trace["rounds"].append(detail)
    if result["kind"] == "timeout":
        raise RuntimeError("Compiler timed out; fix the environment before retrying")
    trace.update(final_code=code, final_compile=result, changed=code != original,
                 status="compiled" if result["passed"] else "compile_failed",
                 finished_at=timestamp(), duration_seconds=time.monotonic() - started)
    return trace


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instances", required=True)
    p.add_argument("--generated", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--conda-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--compile-timeout", type=int, default=180)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true", help="Restart in this directory without reusing old artifacts")
    p.add_argument("--preflight", action="store_true", help="Validate inputs/templates/interpreters without model calls or output files")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.1)
    args = p.parse_args(argv)
    if args.max_rounds < 0 or args.workers < 1 or min(args.compile_timeout, args.timeout, args.retries) < 1:
        p.error("Invalid round/worker/timeout/retry count")
    return args


def validate_inputs(args):
    instances, generated = records(args.instances), records(args.generated)
    if not instances or {x["instance_id"] for x in instances} != {x["instance_id"] for x in generated}:
        raise ValueError("Compile stage requires matching nonempty instance/generated ID sets")
    if any(not isinstance(x.get("code"), str) or not x["code"].strip() for x in generated):
        raise ValueError("Every input record must contain nonempty code")
    return instances, generated


def run(args, instances, generated):
    out = Path(args.output_dir)
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "overwrite", "preflight", "workers")}
    config.update(instances_sha256=sha(Path(args.instances).read_bytes()),
                  generated_sha256=sha(Path(args.generated).read_bytes()), prompt_version=PROMPT_VERSION)
    fingerprint = sha(json.dumps(config, sort_keys=True))
    manifest = out / "input_manifest.json"
    if getattr(args, "overwrite", False):
        if args.resume:
            raise ValueError("overwrite and resume are mutually exclusive")
        trace_dir = out / "instance_traces"
        if trace_dir.exists() and trace_dir.resolve().parent != out.resolve():
            raise ValueError("Refusing to clear traces outside the run directory")
        obsolete = [out / name for name in ("revised_code.jsonl", "summary.json")]
        obsolete.extend(trace_dir.glob("*.json"))
        protected = {Path(args.generated).resolve(), Path(args.instances).resolve()}
        managed = [*obsolete, manifest, out / "run_state.json"]
        if any(path.resolve() in protected for path in managed):
            raise ValueError("Output files must not overwrite input files")
        atomic_write_json(out / "run_state.json", {"status": "running", "started_at": timestamp()})
        for path in obsolete:
            path.unlink(missing_ok=True)
        atomic_write_json(manifest, {"fingerprint": fingerprint, **config})
        print(f"Starting fresh compile run at {timestamp()} (overwrite; no cached results)", flush=True)
    elif manifest.exists():
        if not args.resume:
            raise ValueError("Output already has a run; use a new directory or --resume")
        if json.loads(manifest.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Resume input/config fingerprint mismatch; use a new output directory")
    else:
        if any(p.name not in (".run.lock", "run_transcript.log") for p in out.iterdir()):
            raise ValueError("Output directory is not empty")
        atomic_write_json(manifest, {"fingerprint": fingerprint, **config})
    state = out / "run_state.json"
    atomic_write_json(state, {"status": "running", "started_at": timestamp()})
    trace_dir = out / "instance_traces"
    trace_dir.mkdir(exist_ok=True)
    code_map = {x["instance_id"]: x["code"] for x in generated}
    def client_factory():
        return FeedbackLLMClient(model=args.model, base_url=args.base_url,
                                 timeout=args.timeout, max_retries=args.retries, temperature=args.temperature,
                                 max_tokens=64000, reasoning_effort="low")
    def worker(instance):
        key = instance["instance_id"]
        resolved, source = prepare_template(instance, args.source_root)
        python = Path(args.conda_root) / "envs" / environment_name(instance) / "bin/python"
        if not python.is_file():
            raise FileNotFoundError(f"Missing instance interpreter: {python}")
        path = trace_dir / (key + ".json")
        if args.resume and path.is_file():
            cached = json.loads(path.read_text())
            if (cached.get("fingerprint") == fingerprint and cached.get("template_sha256") == sha(source)
                    and cached.get("status") in ("compiled", "compile_failed")):
                return cached
        trace = repair_instance(resolved, code_map[key], source, python, args, client_factory)
        trace.update(declared_file_path=instance["file_path"], resolved_file_path=resolved["file_path"],
                     declared_line_range=[instance["start_line"], instance["end_line"]],
                     resolved_span=list(target_span(source, resolved)))
        trace["fingerprint"] = fingerprint
        atomic_write_json(path, trace)
        return trace
    results, errors = {}, []
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(worker, x): x["instance_id"] for x in instances}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    trace = future.result()
                    results[key] = trace
                    print(f"compile {len(results)}/{len(instances)} {key} {trace['status']}", flush=True)
                except Exception as exc:
                    errors.append({"instance_id": key, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"compile ERROR {key}: {exc}", flush=True)
        if errors:
            raise RuntimeError(json.dumps(errors, ensure_ascii=False))
        output = [{**x, "code": results[x["instance_id"]]["final_code"]} for x in generated]
        atomic_write_jsonl(out / "revised_code.jsonl", output)
        summary = {"instances": len(output), "statuses": dict(Counter(x["status"] for x in results.values())),
                   "changed_instances": sum(x["changed"] for x in results.values()),
                   "model_rounds": sum(len(x["rounds"]) for x in results.values()),
                   "test_invoked": False, "failure_dataset_modified": False,
                   "duration_seconds_this_invocation": time.monotonic() - started}
        atomic_write_json(out / "summary.json", summary)
        atomic_write_json(state, {"status": "completed", "finished_at": timestamp(),
                                 "records": len(output), "output_sha256": sha((out / "revised_code.jsonl").read_bytes()),
                                 "message": "Processing completed; individual compilation failures may remain. Run tests manually."})
    except BaseException as exc:
        atomic_write_json(state, {"status": "failed", "finished_at": timestamp(), "error": str(exc)})
        raise


def main(argv=None):
    args = parse_args(argv)
    instances, generated = validate_inputs(args)
    if args.preflight:
        errors = []
        for instance in instances:
            try:
                prepare_template(instance, args.source_root)
                python = Path(args.conda_root) / "envs" / environment_name(instance) / "bin/python"
                subprocess.run([str(python), "--version"], capture_output=True, timeout=15, check=True)
            except Exception as exc:
                errors.append({"instance_id": instance["instance_id"], "error": str(exc)})
        print(json.dumps({"instances": len(instances), "errors": errors}, indent=2))
        return int(bool(errors))
    import fcntl
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, instances, generated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
