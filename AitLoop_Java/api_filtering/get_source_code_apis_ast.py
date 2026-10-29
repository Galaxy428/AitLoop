import argparse
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


TESTBED_JAVA_PROJECTS: Path
HUMANEVO_JAVA_JSON: Path
OUT_DIR: Path
CACHE_DIR: Path
TOOLS_JAVAPARSER_DIR: Path
JAVAPARSER_CP: str
WORKSPACE_PREFIX = ""

DEBUG_ONLY_ONE_INSTANCE = False
DEBUG_INSTANCE_ID = "2858dcd1057d"
MAX_WORKERS = 1


def _run(cmd: List[str], cwd: Path, timeout_s: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _repo_version_to_project_dir(repo: str, version: str) -> Path:
    folder = f"{repo.replace('/', '__')}__{version}"
    return TESTBED_JAVA_PROJECTS / folder


def _git_hard_reset_clean(repo_dir: Path) -> None:
    _run(["git", "reset", "--hard"], cwd=repo_dir, timeout_s=300)
    _run(["git", "clean", "-fd"], cwd=repo_dir, timeout_s=300)


def _checkout_base(repo_dir: Path, base_commit: str) -> None:
    _git_hard_reset_clean(repo_dir)
    r = _run(["git", "cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=repo_dir, timeout_s=60)
    if r.returncode != 0:
        raise RuntimeError(f"base_commit not found: {base_commit}")
    r = _run(["git", "checkout", base_commit, "-f"], cwd=repo_dir, timeout_s=300)
    if r.returncode != 0:
        raise RuntimeError(f"git checkout failed: {r.stderr.strip()}")
    _git_hard_reset_clean(repo_dir)


def _is_core_java_file(path: Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    bad_parts = [
        "/src/test/",
        "/test/",
        "/tests/",
        "/testing/",
        "/src/it/",
        "/integrationtest/",
        "/integration-test/",
        "/target/",
        "/build/",
        "/out/",
        "/generated/",
        "/gen/",
        "/bin/",
        "/dist/",
        "/.git/",
        "/node_modules/",
        "/vendor/",
    ]
    return not any(bp in s for bp in bad_parts)


def _iter_core_java_files(repo_dir: Path) -> Iterable[Path]:
    for p in repo_dir.rglob("*.java"):
        if p.is_file() and _is_core_java_file(p):
            yield p


def _run_java_api_extractor_for_repo(repo_dir: Path, timeout_s: int = 1800) -> List[Dict[str, Any]]:
    r = _run(
        [
            "java",
            "-cp",
            JAVAPARSER_CP,
            "ApiLibraryExtractor",
            str(repo_dir),
        ],
        cwd=TOOLS_JAVAPARSER_DIR,
        timeout_s=timeout_s,
    )
    if r.returncode != 0:
        return []
    try:
        data = json.loads(r.stdout)
        if isinstance(data, dict) and isinstance(data.get("entries"), list):
            return data["entries"]
        if isinstance(data, list):
            return data
        return []
    except Exception:
        return []


@dataclass(frozen=True)
class Instance:
    instance_id: str
    repo: str
    version: str
    base_commit: str
    file_path: str
    func_name: str


def _load_instances(humanevo_java_json: Path) -> List[Instance]:
    with open(humanevo_java_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[Instance] = []
    for d in data:
        out.append(
            Instance(
                instance_id=d["instance_id"],
                repo=d["repo"],
                version=str(d["version"]),
                base_commit=d["base_commit"],
                file_path=str(d.get("file_path", "")),
                func_name=str(d.get("func_name", "")),
            )
        )
    return out


def _norm_rel_path(p: str) -> str:
    if not p:
        return ""
    p = str(p).replace("\\", "/")
    if p.startswith("/"):
        p = p.lstrip("/")
    return p


def _postprocess_remove_target_function_from_api_lib(
    api_lib_obj: Dict[str, Any],
    inst: Instance,
) -> Tuple[Dict[str, Any], bool, bool]:
    """Remove exactly the target function API.

    Match rule:
    - api_entry.file_path endswith inst.file_path
    - api_entry.api_class_function_signature == inst.func_name
    """
    target_rel = _norm_rel_path(inst.file_path)
    target_sig = str(inst.func_name or "").strip()
    if not target_rel or not target_sig:
        return api_lib_obj, False, False

    src = api_lib_obj.get("source_apis", [])
    if not isinstance(src, list):
        return api_lib_obj, False, False

    removed = False
    saw_suffix_match = False
    kept: List[Dict[str, Any]] = []
    for e in src:
        fp = str(e.get("file_path", "")).replace("\\", "/")
        if not fp.endswith(target_rel):
            kept.append(e)
            continue
        saw_suffix_match = True
        decl = str(e.get("api_class_function_signature", "")).strip()
        if decl and decl == target_sig:
            removed = True
            continue
        kept.append(e)

    if not removed:
        return api_lib_obj, False, saw_suffix_match

    new_obj = dict(api_lib_obj)
    new_obj["source_apis"] = kept
    return new_obj, True, saw_suffix_match


def _postprocess_remove_target_from_dir(
    instances: List[Instance],
    api_lib_dir: Path,
    overwrite: bool,
) -> Tuple[int, int, List[str], int, int]:
    by_id = {x.instance_id: x for x in instances}
    ok = 0
    bad = 0
    failed_suffix_but_no_sig: List[str] = []
    failed_no_suffix = 0
    failed_missing_inst_fields = 0
    for p in sorted(api_lib_dir.glob("*_source_code_apis.json")):
        instance_id = p.name.split("_source_code_apis.json")[0]
        inst = by_id.get(instance_id)
        if not inst:
            continue
        if not inst.file_path or not inst.func_name:
            failed_missing_inst_fields += 1
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            bad += 1
            continue

        new_obj, removed, saw_suffix_match = _postprocess_remove_target_function_from_api_lib(obj, inst)
        if not removed:
            if saw_suffix_match:
                failed_suffix_but_no_sig.append(instance_id)
            else:
                failed_no_suffix += 1

        out_path = p if overwrite else (p.parent / f"{instance_id}_source_code_apis__pre_target.json")
        try:
            out_path.write_text(json.dumps(new_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            ok += 1
        except Exception:
            bad += 1
    return ok, bad, failed_suffix_but_no_sig, failed_no_suffix, failed_missing_inst_fields


def _extract_for_instance(
    inst: Instance,
    out_dir: Path,
    cache_dir: Path,
) -> Tuple[str, bool, str]:
    project_dir = _repo_version_to_project_dir(inst.repo, inst.version)
    if not project_dir.exists():
        return inst.instance_id, False, f"project dir not found: {project_dir}"

    cache_key = f"{inst.instance_id}__{inst.base_commit}"
    cache_path = cache_dir / f"{cache_key}__ast_api.json"
    out_path = out_dir / f"{inst.instance_id}_source_code_apis.json"
    if cache_path.exists() and not out_path.exists():
        out_path.write_bytes(cache_path.read_bytes())
        return inst.instance_id, True, "cache hit"
    if out_path.exists():
        return inst.instance_id, True, "already exists"

    try:
        _checkout_base(project_dir, inst.base_commit)
    except Exception as e:
        return inst.instance_id, False, f"base_commit checkout failed: {e}"

    apis: List[Dict[str, Any]] = []
    api_id = 1
    entries = _run_java_api_extractor_for_repo(project_dir, timeout_s=1800)
    for e in entries:
        rel_path = str(e.get("file_path", ""))
        abs_path = str(project_dir / rel_path) if rel_path else str(project_dir)
        abs_path = abs_path.replace("\\", "/")
        if abs_path.startswith(WORKSPACE_PREFIX):
            abs_path = abs_path[len(WORKSPACE_PREFIX) :]
        e["file_path"] = abs_path
        e["api_id"] = f"{inst.instance_id}_{api_id}"
        api_id += 1
        apis.append(e)

    result = {
        "instance_id": inst.instance_id,
        "repo": inst.repo,
        "base_commit": inst.base_commit,
        "version": inst.version,
        "source_apis": apis,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return inst.instance_id, True, f"ok apis={len(apis)} base_commit={inst.base_commit}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testbed-root", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--javaparser-dir", type=Path, required=True)
    parser.add_argument("--workspace-prefix", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--instance_id", default="")
    parser.add_argument(
        "--postprocess_remove_target",
        action="store_true",
        help="Postprocess existing api libs: remove the target function API based on (file_path suffix) and (signature==func_name).",
    )
    parser.add_argument(
        "--postprocess_overwrite",
        action="store_true",
        help="When postprocessing, overwrite original *_source_code_apis.json instead of writing *_source_code_apis__pre_target.json.",
    )
    parser.add_argument(
        "--postprocess_failed_out",
        default="",
        help="If set, write failed instance_id list to this path as JSON.",
    )
    args = parser.parse_args()

    global TESTBED_JAVA_PROJECTS, HUMANEVO_JAVA_JSON, OUT_DIR, CACHE_DIR
    global TOOLS_JAVAPARSER_DIR, JAVAPARSER_CP, WORKSPACE_PREFIX, MAX_WORKERS
    TESTBED_JAVA_PROJECTS = args.testbed_root
    HUMANEVO_JAVA_JSON = args.instances
    OUT_DIR = args.output_dir
    CACHE_DIR = args.cache_dir
    TOOLS_JAVAPARSER_DIR = args.javaparser_dir
    JAVAPARSER_CP = f"{TOOLS_JAVAPARSER_DIR}/*:{TOOLS_JAVAPARSER_DIR}"
    WORKSPACE_PREFIX = args.workspace_prefix
    MAX_WORKERS = args.workers
    if MAX_WORKERS < 1:
        parser.error("--workers must be positive")

    instances = _load_instances(HUMANEVO_JAVA_JSON)
    if args.instance_id:
        instances = [x for x in instances if x.instance_id == args.instance_id]
    elif DEBUG_ONLY_ONE_INSTANCE:
        chosen = [x for x in instances if x.instance_id == DEBUG_INSTANCE_ID]
        instances = chosen if chosen else instances[:1]

    if args.postprocess_remove_target:
        ok, bad, failed_suffix_but_no_sig, failed_no_suffix, failed_missing_inst_fields = _postprocess_remove_target_from_dir(
            instances=instances,
            api_lib_dir=OUT_DIR,
            overwrite=bool(args.postprocess_overwrite),
        )
        print(
            f"postprocess ok={ok} bad={bad} "
            f"failed_suffix_but_no_sig={len(failed_suffix_but_no_sig)} "
            f"failed_no_suffix={failed_no_suffix} missing_inst_fields={failed_missing_inst_fields}"
        )
        if failed_suffix_but_no_sig:
            print("postprocess_failed_instance_id=", failed_suffix_but_no_sig)
            if str(args.postprocess_failed_out).strip():
                try:
                    Path(str(args.postprocess_failed_out)).write_text(
                        json.dumps(failed_suffix_but_no_sig, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except Exception:
                    pass
        return

    out_dir = OUT_DIR
    cache_dir = CACHE_DIR

    ok = 0
    bad = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [
            ex.submit(
                _extract_for_instance,
                inst,
                out_dir,
                cache_dir,
            )
            for inst in instances
        ]
        for fut in as_completed(futs):
            instance_id, success, msg = fut.result()
            if success:
                ok += 1
            else:
                bad += 1
            print(f"[{instance_id}] {('OK' if success else 'FAIL')} {msg}")
    print(f"done ok={ok} bad={bad}")


if __name__ == "__main__":
    main()


