"""TF-IDF H1/H2 feedback on a manually selected post-compilation failure set."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from feedback_core import atomic_write_json, atomic_write_jsonl, load_json_or_jsonl

def records(path):
    value = load_json_or_jsonl(path)
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"Expected a record list: {path}")
    return value


def sha(value):
    raw = value if isinstance(value, bytes) else str(value).encode()
    return hashlib.sha256(raw).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile-run-dir", required=True)
    p.add_argument("--instances", required=True, help="Manually maintained failed-instance JSON; never rewritten")
    p.add_argument("--final-instances", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--api-library-dir", required=True)
    p.add_argument("--internal-usage-dir", required=True)
    p.add_argument("--target-source-root", required=True)
    p.add_argument("--llm-workers", type=int, default=4)
    p.add_argument("--h1-top-k", type=int, default=20)
    p.add_argument("--h1-full-source-top-k", type=int, default=5)
    # 针对 GPT/Claude/Gemini API 反馈：将模型和协议配置透传给原 H1/H2 pipeline，不改反馈逻辑。
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=64000)
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"], default="low")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight", action="store_true", help="Validate handoff without calling models or writing outputs")
    return p.parse_args(argv)


def validate_handoff(args):
    upstream = Path(args.compile_run_dir).resolve()
    if upstream == Path(args.output_dir).resolve():
        raise ValueError("API output must not overwrite the compile run")
    state = json.loads((upstream / "run_state.json").read_text())
    generated = upstream / "revised_code.jsonl"
    if state.get("status") != "completed":
        raise ValueError("Compilation processing has not completed")
    if state.get("output_sha256") != sha(generated.read_bytes()):
        raise ValueError("Compiled output hash does not match completed run state")
    compiled, final, selected = records(generated), records(args.final_instances), records(args.instances)
    if any(not isinstance(x.get("code"), str) or not x["code"].strip() for x in compiled):
        raise ValueError("Compiled output contains missing/empty code")
    final_ids = {x["instance_id"] for x in final}
    if not final_ids or final_ids != {x["instance_id"] for x in compiled} or state.get("records") != len(compiled):
        raise ValueError("Compiled output must cover the full final-instance set")
    if not {x["instance_id"] for x in selected}.issubset(final_ids):
        raise ValueError("Manual failure set contains unknown IDs")
    if args.llm_workers < 1 or not 0 <= args.h1_full_source_top_k <= args.h1_top_k or args.h1_top_k < 1:
        raise ValueError("Invalid worker or retrieval settings")
    if min(args.timeout, args.retries, args.max_tokens) < 1:
        raise ValueError("Invalid model timeout/retry/token settings")
    return generated, compiled, selected


def pipeline_argv(args, generated):
    result = ["--instances", args.instances, "--final-instances", args.final_instances,
              "--generated", str(generated), "--input-origin", "after_compile_feedback",
              "--manual-failures-only", "--api-library-dir", args.api_library_dir,
              "--internal-usage-dir", args.internal_usage_dir, "--target-docs", args.final_instances,
              "--target-source-root", args.target_source_root, "--output-dir", args.output_dir,
              "--stage", "all", "--h1-top-k", str(args.h1_top_k),
              "--h1-full-source-top-k", str(args.h1_full_source_top_k),
              "--llm-workers", str(args.llm_workers), "--model", args.model,
              "--base-url", args.base_url, "--timeout", str(args.timeout),
              "--retries", str(args.retries), "--temperature", str(args.temperature),
              "--max-tokens", str(args.max_tokens), "--reasoning-effort", args.reasoning_effort]
    if args.disable_thinking:
        result.append("--disable-thinking")
    if args.resume:
        result.append("--resume")
    return result


def main(argv=None):
    args = parse_args(argv)
    generated, compiled, selected = validate_handoff(args)
    print(f"Input: {generated}; manual feedback instances: {len(selected)}; final records: {len(compiled)}", flush=True)
    if args.preflight:
        return 0
    import fcntl
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {k: v for k, v in vars(args).items() if k not in ("resume", "preflight", "llm_workers")}
        config.update(generated_sha256=sha(generated.read_bytes()),
                      selected_sha256=sha(Path(args.instances).read_bytes()),
                      final_instances_sha256=sha(Path(args.final_instances).read_bytes()))
        manifest = out / "compile_handoff.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text()) != config:
                raise ValueError("Existing API run requires --resume with identical handoff inputs/config")
        else:
            if any(p.name not in (".handoff.lock", "run_transcript.log") for p in out.iterdir()):
                raise ValueError("API output directory is not empty")
            atomic_write_json(manifest, config)
        if not selected:
            atomic_write_jsonl(out / "revised_code.jsonl", compiled)
            atomic_write_json(out / "summary.json", {"feedback_instances": 0,
                              "carried_forward_compiled_instances": len(compiled), "test_invoked": False})
            atomic_write_json(out / "run_state.json", {"status": "completed", "finished_at": timestamp(),
                              "revised_records": len(compiled), "feedback_instances": 0})
            return 0
        from pipeline import main as run_pipeline
        return run_pipeline(pipeline_argv(args, generated))


if __name__ == "__main__":
    raise SystemExit(main())
