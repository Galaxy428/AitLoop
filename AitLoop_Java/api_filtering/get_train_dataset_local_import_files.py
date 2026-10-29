import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

TESTBED_JAVA_PROJECTS: Path
TESTBED_JAVA_PROJECTS_BUILD_CACHE: Path
HUMANEVO_JAVA_JSON: Path
API_LIB_DIR: Path
OUT_CALL_DIR: Path
CACHE_DIR: Path
CALL_FILE_CACHE_DIR: Path
TOOLS_JAVAPARSER_DIR: Path
JAVAPARSER_CP: str
WORKSPACE_PREFIX = ""
MAP_JAVA_REPO_TO_BUILD: Dict[str, str] = {}
MAP_JAVA_REPO_TO_TEST: Dict[str, str] = {}

DEBUG_ONLY_ONE_INSTANCE = False
DEBUG_INSTANCE_ID = "19581e27de7c"
MAX_WORKERS = 1

TOOL_VERSION = "calls_v4_cp_buildcache_symbols_2026-02-28"

VERBOSE = False
PRINT_EVERY_N_FILES = 10
MAX_FILES = 0
MAX_EDGE_SAMPLES_PER_FILE = 3

SHOW_IMPORT_OVERLAP = False
IMPORT_OVERLAP_TOPK = 50

FORCE_RERUN = False
DO_VERIFY_BUILD = False


def _run(cmd: List[str], cwd: Path, timeout_s: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _run_shell(cmd: str, cwd: Path, timeout_s: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        shell=True,
    )


def _cache_path_for_project(project_dir: Path, name: str) -> Path:
    h = hashlib.sha256(str(project_dir).encode("utf-8", errors="ignore")).hexdigest()[:16]
    return Path("/tmp") / f"humanevo_{name}_{h}.txt"


def _is_maven_project(project_dir: Path) -> bool:
    return (project_dir / "pom.xml").exists()


def _is_gradle_project(project_dir: Path) -> bool:
    return (
        (project_dir / "build.gradle").exists()
        or (project_dir / "build.gradle.kts").exists()
        or (project_dir / "gradlew").exists()
    )


def _repo_version_to_project_dir(repo: str, version: str) -> Path:
    folder = f"{repo.replace('/', '__')}__{version}"
    return TESTBED_JAVA_PROJECTS / folder


def _repo_version_to_build_cache_dir(repo: str, version: str) -> Path:
    folder = f"{repo.replace('/', '__')}__{version}"
    return TESTBED_JAVA_PROJECTS_BUILD_CACHE / folder


def _repo_version_commit_to_build_cache_dir(repo: str, version: str, commit: str) -> Path:
    base = _repo_version_to_build_cache_dir(repo, version)
    c = (commit or "").strip()
    if not c:
        return base
    return base / c


def _git_hard_reset_clean_x(repo_dir: Path) -> None:
    _run(["git", "restore", "."], cwd=repo_dir, timeout_s=300)
    _run(["git", "reset", "HEAD", "."], cwd=repo_dir, timeout_s=300)
    _run(["git", "reset", "--hard"], cwd=repo_dir, timeout_s=300)
    _run(["git", "clean", "-fdx"], cwd=repo_dir, timeout_s=300)


def _checkout_base(repo_dir: Path, base_commit: str) -> None:
    _git_hard_reset_clean_x(repo_dir)
    r = _run(["git", "cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=repo_dir, timeout_s=60)
    if r.returncode != 0:
        raise RuntimeError(f"base_commit not found: {base_commit}")
    r = _run(["git", "checkout", base_commit, "-f"], cwd=repo_dir, timeout_s=300)
    if r.returncode != 0:
        raise RuntimeError(f"git checkout failed: {r.stderr.strip()}")
    _git_hard_reset_clean_x(repo_dir)


def _split_classpath(cp: str) -> List[str]:
    if not cp:
        return []
    cp = cp.strip()
    if not cp:
        return []
    parts = [p for p in cp.split(":") if p]
    out: List[str] = []
    seen: set = set()
    for p in parts:
        if p in seen:
            continue
        seen.add(p)
        try:
            if p.endswith(".jar") and Path(p).exists():
                out.append(p)
        except Exception:
            continue
    return out


def _find_nearest_pom_dir(project_dir: Path, rel_file_path: str) -> Path:
    try:
        p = (project_dir / rel_file_path)
    except Exception:
        return project_dir
    cur = p.parent
    while True:
        try:
            if (cur / "pom.xml").exists():
                return cur
        except Exception:
            pass
        if cur == project_dir or cur.parent == cur:
            break
        cur = cur.parent
    return project_dir


def _get_maven_dependency_classpath(
    project_dir: Path,
    *,
    module_dir: Optional[Path] = None,
    timeout_s: int = 600,
    use_cache: bool = True,
    verbose: bool = False,
) -> List[str]:
    cache = _cache_path_for_project(module_dir or project_dir, "mvn_cp_test")
    if use_cache and cache.exists():
        return _split_classpath(cache.read_text(encoding="utf-8", errors="ignore"))

    out_file = _cache_path_for_project(module_dir or project_dir, "mvn_cp_build")
    cmd = [
        "mvn",
        "-q",
        "-DincludeScope=test",
        f"-Dmdep.outputFile={out_file}",
        "dependency:build-classpath",
    ]
    if verbose:
        print(f"[mvn-cp] module_dir={module_dir or project_dir}")
    r = _run(cmd, cwd=(module_dir or project_dir), timeout_s=timeout_s)
    if r.returncode != 0:
        log = _cache_path_for_project(module_dir or project_dir, "mvn_cp_err")
        try:
            log.write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""), encoding="utf-8")
        except Exception:
            pass
        if verbose:
            print(f"[mvn-cp] FAILED returncode={r.returncode} log={log}")
        if not verbose:
            cache.write_text("", encoding="utf-8")
        return []

    if not out_file.exists():
        cache.write_text("", encoding="utf-8")
        return []
    cp = out_file.read_text(encoding="utf-8", errors="ignore")
    cache.write_text(cp, encoding="utf-8")
    return _split_classpath(cp)


def _get_gradle_dependency_classpath(
    project_dir: Path,
    timeout_s: int = 600,
    use_cache: bool = True,
) -> List[str]:
    cache = _cache_path_for_project(project_dir, "gradle_cp_test")
    if use_cache and cache.exists():
        return _split_classpath(cache.read_text(encoding="utf-8", errors="ignore"))

    init_script = _cache_path_for_project(project_dir, "gradle_init_cp")
    init_script.write_text(
        """
allprojects {
  tasks.register('humanevoPrintTestRuntimeClasspath') {
    doLast {
      def cfg = null
      if (project.configurations.findByName('testRuntimeClasspath') != null) {
        cfg = project.configurations.testRuntimeClasspath
      } else if (project.configurations.findByName('runtimeClasspath') != null) {
        cfg = project.configurations.runtimeClasspath
      }
      if (cfg == null) {
        println ''
        return
      }
      def files = cfg.resolve().collect { it.absolutePath }.join(':')
      println files
    }
  }
}
""".strip(),
        encoding="utf-8",
    )

    gradle_cmd = "./gradlew" if (project_dir / "gradlew").exists() else "gradle"
    cmd = [gradle_cmd, "-q", "-I", str(init_script), "humanevoPrintTestRuntimeClasspath"]

    r = _run(cmd, cwd=project_dir, timeout_s=timeout_s)
    if r.returncode != 0:
        cache.write_text("", encoding="utf-8")
        return []

    cp = (r.stdout or "").strip()
    cache.write_text(cp, encoding="utf-8")
    return _split_classpath(cp)


def _guess_dependency_jars(project_dir: Path, *, rel_file_path: str, verbose: bool) -> List[str]:
    if _is_maven_project(project_dir):
        module_dir = _find_nearest_pom_dir(project_dir, rel_file_path)
        return _get_maven_dependency_classpath(
            project_dir,
            module_dir=module_dir,
            use_cache=not verbose,
            verbose=verbose,
        )
    if _is_gradle_project(project_dir):
        jars = _get_gradle_dependency_classpath(project_dir, use_cache=not verbose)
        if verbose and len(jars) <= 1:
            print(f"[gradle-cp] WARNING: very short classpath jars={len(jars)}")
        return jars
    return []


def _guess_classpath_entries(project_dir: Path) -> List[str]:
    candidates = [
        project_dir / "target" / "classes",
        project_dir / "target" / "test-classes",
        project_dir / "build" / "classes" / "java" / "main",
        project_dir / "build" / "classes" / "java" / "test",
    ]

    try:
        for p in project_dir.rglob("target/classes"):
            if p.is_dir():
                candidates.append(p)
        for p in project_dir.rglob("target/test-classes"):
            if p.is_dir():
                candidates.append(p)
        for p in project_dir.rglob("build/classes/java/main"):
            if p.is_dir():
                candidates.append(p)
        for p in project_dir.rglob("build/classes/java/test"):
            if p.is_dir():
                candidates.append(p)
    except Exception:
        pass

    out: List[str] = []
    seen: set = set()
    for c in candidates:
        try:
            if not c.exists() or not c.is_dir():
                continue
            s = str(c)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
        except Exception:
            continue
    return out


def _collect_project_target_jars(build_cache_project_dir: Path) -> List[str]:
    if not build_cache_project_dir.exists() or not build_cache_project_dir.is_dir():
        return []
    jars: List[str] = []
    seen: set = set()
    try:
        for p in build_cache_project_dir.rglob("target/*.jar"):
            if not p.is_file():
                continue
            s = str(p)
            if s in seen:
                continue
            seen.add(s)
            jars.append(s)
    except Exception:
        return []
    return jars


def _collect_gradle_lib_jars(build_cache_project_dir: Path) -> List[str]:
    if not build_cache_project_dir.exists() or not build_cache_project_dir.is_dir():
        return []
    jars: List[str] = []
    seen: set = set()
    try:
        for p in build_cache_project_dir.rglob("build/libs/*.jar"):
            if not p.is_file():
                continue
            s = str(p)
            if s in seen:
                continue
            seen.add(s)
            jars.append(s)
    except Exception:
        return []
    return jars


def _module_dir_rel_to_project(project_dir: Path, module_dir: Path) -> str:
    try:
        rel = str(module_dir.relative_to(project_dir)).replace("\\", "/")
        rel = rel.strip()
        if rel in {".", "./"}:
            return ""
        return rel
    except Exception:
        return ""


def _ensure_maven_module_built(build_cache_project_dir: Path, module_rel: str, *, verbose: bool) -> List[str]:
    module_dir = build_cache_project_dir / module_rel if module_rel else build_cache_project_dir
    if not module_dir.exists():
        return []

    safe_mod = module_rel.replace("/", "_") if module_rel else "_root"
    marker_ok = build_cache_project_dir / f".humanevo_mvn_built_{safe_mod}"
    marker_attempt = build_cache_project_dir / f".humanevo_mvn_build_attempted_{safe_mod}"
    if marker_ok.exists() or marker_attempt.exists():
        return _collect_project_target_jars(module_dir)

    if verbose:
        print(f"[mvn-build] building module_dir={module_dir}")
    r = _run(["mvn", "-q", "-DskipTests", "package"], cwd=module_dir, timeout_s=3600)
    if r.returncode != 0:
        log = _cache_path_for_project(module_dir, f"mvn_build_err_{safe_mod}")
        try:
            log.write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""), encoding="utf-8")
        except Exception:
            pass
        if verbose:
            print(f"[mvn-build] FAILED returncode={r.returncode} log={log}")
        try:
            marker_attempt.write_text("fail", encoding="utf-8")
        except Exception:
            pass
        return _collect_project_target_jars(module_dir)

    try:
        marker_ok.write_text("ok", encoding="utf-8")
    except Exception:
        pass
    return _collect_project_target_jars(module_dir)


def _ensure_maven_reactor_built(build_cache_project_dir: Path, module_rel: str, *, verbose: bool) -> None:
    if not build_cache_project_dir.exists() or not build_cache_project_dir.is_dir():
        return

    safe_mod = module_rel.replace("/", "_") if module_rel else "_root"
    marker_ok = build_cache_project_dir / f".humanevo_mvn_reactor_built_{safe_mod}"
    marker_attempt = build_cache_project_dir / f".humanevo_mvn_reactor_build_attempted_{safe_mod}"
    if marker_ok.exists() or marker_attempt.exists():
        return

    if not module_rel:
        return

    if verbose:
        print(f"[mvn-build] building reactor -pl {module_rel} -am in {build_cache_project_dir}")

    cmd = [
        "mvn",
        "-q",
        "-DskipTests",
        "-pl",
        module_rel,
        "-am",
        "package",
    ]
    r = _run(cmd, cwd=build_cache_project_dir, timeout_s=7200)
    if r.returncode != 0:
        log = _cache_path_for_project(build_cache_project_dir, f"mvn_reactor_build_err_{safe_mod}")
        try:
            log.write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""), encoding="utf-8")
        except Exception:
            pass
        if verbose:
            print(f"[mvn-build] REACTOR BUILD FAILED returncode={r.returncode} log={log}")
        try:
            marker_attempt.write_text("fail", encoding="utf-8")
        except Exception:
            pass
        return

    try:
        marker_ok.write_text("ok", encoding="utf-8")
    except Exception:
        pass


def _ensure_gradle_module_built(build_cache_project_dir: Path, module_rel: str, *, verbose: bool) -> None:
    if not build_cache_project_dir.exists() or not build_cache_project_dir.is_dir():
        return

    safe_mod = module_rel.replace("/", "_") if module_rel else "_root"
    marker_ok = build_cache_project_dir / f".humanevo_gradle_built_{safe_mod}"
    marker_attempt = build_cache_project_dir / f".humanevo_gradle_build_attempted_{safe_mod}"
    if marker_ok.exists() or marker_attempt.exists():
        return

    gradle_cmd = "./gradlew" if (build_cache_project_dir / "gradlew").exists() else "gradle"

    tasks: List[str] = []
    if module_rel:
        task = ":" + module_rel.replace("/", ":") + ":assemble"
        tasks = [task]
    else:
        tasks = ["assemble"]

    if verbose:
        print(f"[gradle-build] building {tasks} in {build_cache_project_dir}")

    r = _run([gradle_cmd, "-q", *tasks], cwd=build_cache_project_dir, timeout_s=7200)
    if r.returncode != 0:
        log = _cache_path_for_project(build_cache_project_dir, f"gradle_build_err_{safe_mod}")
        try:
            log.write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""), encoding="utf-8")
        except Exception:
            pass
        if verbose:
            print(f"[gradle-build] FAILED returncode={r.returncode} log={log}")
        try:
            marker_attempt.write_text("fail", encoding="utf-8")
        except Exception:
            pass
        return

    try:
        marker_ok.write_text("ok", encoding="utf-8")
    except Exception:
        pass


def _norm_rel_path(p: str) -> str:
    if not p:
        return ""
    p = str(p).replace("\\", "/")
    if p.startswith("/"):
        p = p.lstrip("/")
    return p


def _guess_source_roots(project_dir: Path) -> List[str]:
    candidates = [
        project_dir / "src" / "main" / "java",
        project_dir / "src" / "test" / "java",
        project_dir / "src",
    ]

    gen_candidates = [
        project_dir / "target" / "generated-sources",
        project_dir / "target" / "generated-test-sources",
        project_dir / "build" / "generated",
        project_dir / "build" / "generated-src",
    ]
    candidates.extend(gen_candidates)

    try:
        for p in project_dir.rglob("target/generated-sources"):
            candidates.append(p)
        for p in project_dir.rglob("target/generated-test-sources"):
            candidates.append(p)
        for p in project_dir.rglob("build/generated"):
            candidates.append(p)
        for p in project_dir.rglob("build/generated-src"):
            candidates.append(p)
    except Exception:
        pass

    out: List[str] = []
    for c in candidates:
        if c.exists() and c.is_dir():
            out.append(str(c))
    if not out:
        out = [str(project_dir)]
    return out


def _merge_build_cache_source_roots(roots: List[str], build_cache_dir: Path) -> List[str]:
    if not build_cache_dir.exists() or not build_cache_dir.is_dir():
        return roots
    extra = _guess_source_roots(build_cache_dir)
    seen: set = set(roots)
    for r in extra:
        if r not in seen:
            roots.append(r)
            seen.add(r)
    return roots


def _run_java_call_extractor(
    java_file: Path,
    rel_path: str,
    source_roots: List[str],
    classpath_entries: List[str],
    timeout_s: int = 300,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    cmd = [
        "java",
        "-cp",
        JAVAPARSER_CP,
        "InternalCallExtractor",
        str(java_file),
        rel_path,
        *source_roots,
        "--cp",
        *classpath_entries,
    ]
    r = _run(cmd, cwd=TOOLS_JAVAPARSER_DIR, timeout_s=timeout_s)
    if r.returncode != 0:
        if verbose and r.stderr:
            print("[InternalCallExtractor] stderr:\n" + r.stderr)
        return []
    try:
        data = json.loads(r.stdout)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _is_core_java_file(path: Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    name = path.name
    stem = path.stem
    if name.endswith(".java") and (stem.startswith("Test") or stem.endswith("Test")):
        return False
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


_RE_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([^;]+)\s*;\s*$", re.MULTILINE)
_RE_PACKAGE = re.compile(r"^\s*package\s+([\w\.]+)\s*;\s*$", re.MULTILINE)


def _extract_imports_from_java_source(src: str) -> List[str]:
    if not src:
        return []
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//.*?$", "", src, flags=re.MULTILINE)
    imports = []
    for m in _RE_IMPORT.finditer(src):
        imp = m.group(1).strip()
        if imp:
            imports.append(imp)
    return imports


def _extract_package_from_java_source(src: str) -> str:
    if not src:
        return ""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//.*?$", "", src, flags=re.MULTILINE)
    m = _RE_PACKAGE.search(src)
    return m.group(1).strip() if m else ""


def _project_prefixes_from_target_file(target_file: Path) -> List[str]:
    try:
        src = target_file.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    pkg = _extract_package_from_java_source(src)
    prefixes: List[str] = []
    if pkg:
        parts = pkg.split(".")
        if len(parts) >= 3:
            prefixes.append(".".join(parts[:3]))
        else:
            prefixes.append(pkg)

    seen = set()
    out = []
    for p in prefixes:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _filter_project_internal_imports(imports: List[str], project_prefixes: List[str]) -> List[str]:
    if not imports or not project_prefixes:
        return []
    out: List[str] = []
    for imp in imports:
        if any(imp.startswith(pref + ".") or imp == pref for pref in project_prefixes):
            out.append(imp)
    return out


def _read_imports(java_file: Path) -> List[str]:
    try:
        src = java_file.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    return _extract_imports_from_java_source(src)


def _compute_import_overlap_report(
    project_dir: Path,
    target_files: List[Path],
) -> Tuple[List[Path], Dict[str, Any]]:
    target_imports: set = set()
    project_prefixes: List[str] = []
    for tf in target_files:
        if tf.exists() and tf.is_file():
            project_prefixes = _project_prefixes_from_target_file(tf)
            break

    for tf in target_files:
        imps = _read_imports(tf)
        imps = _filter_project_internal_imports(imps, project_prefixes)
        target_imports.update(imps)

    if not target_imports:
        return [], {
            "target_files": [str(x.relative_to(project_dir)).replace("\\", "/") for x in target_files],
            "project_prefixes": project_prefixes,
            "target_imports": [],
            "threshold_used": 0,
            "candidates": [],
        }

    target_paths = {path.resolve() for path in target_files}
    all_files = [path for path in _iter_core_java_files(project_dir) if path.resolve() not in target_paths]
    scored: List[Tuple[int, str, List[str], Path]] = []
    for p in all_files:
        rel = str(p.relative_to(project_dir)).replace("\\", "/")
        imps = _filter_project_internal_imports(_read_imports(p), project_prefixes)
        if not imps:
            continue
        overlap_imps = sorted(set(imps) & target_imports)
        overlap = len(overlap_imps)
        if overlap <= 0:
            continue
        scored.append((overlap, rel, overlap_imps, p))

    threshold_used = 1
    selected = sorted(scored, key=lambda item: item[1])

    candidate_files = [p for (_ov, _rel, _imps, p) in selected]
    report = {
        "target_files": [str(x.relative_to(project_dir)).replace("\\", "/") for x in target_files],
        "project_prefixes": project_prefixes,
        "target_imports": sorted(target_imports),
        "threshold_used": threshold_used,
        "candidates": [
            {"rel_path": rel, "overlap": ov, "overlap_imports": imps}
            for (ov, rel, imps, _p) in selected
        ],
    }
    return candidate_files, report


@dataclass(frozen=True)
class Instance:
    instance_id: str
    repo: str
    version: str
    base_commit: str
    file_path: str


def _load_instances(humanevo_java_json: Path) -> List[Instance]:
    with open(humanevo_java_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[Instance] = []
    for d in data:
        out.append(
            Instance(
                instance_id=str(d["instance_id"]),
                repo=str(d["repo"]),
                version=str(d["version"]),
                base_commit=str(d["base_commit"]),
                file_path=str(d.get("file_path", "")),
            )
        )
    return out


def _load_api_key_map(api_lib_path: Path) -> Dict[str, str]:
    with open(api_lib_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out: Dict[str, str] = {}
    for e in obj.get("source_apis", []):
        k = e.get("api_key", "")
        api_id = e.get("api_id", "")
        if k and api_id:
            out[k] = api_id
    return out


def _load_api_objs(api_lib_path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    with open(api_lib_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    by_key: Dict[str, Dict[str, Any]] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for e in obj.get("source_apis", []):
        k = e.get("api_key", "")
        if k:
            by_key[k] = e
        api_id = e.get("api_id", "")
        if api_id:
            by_id[api_id] = e
    return by_key, by_id


def _caller_fields_from_api_obj(api_obj: Dict[str, Any]) -> Dict[str, Any]:
    if not api_obj:
        return {
            "function_signature": "",
            "docstring": "",
            "source_code": "",
            "file_path": "",
        }
    if "api_class_function_signature" in api_obj:
        return {
            "function_signature": api_obj.get("api_class_function_signature", ""),
            "docstring": api_obj.get("api_class_function_docstring", ""),
            "source_code": api_obj.get("api_class_function_source_code", ""),
            "file_path": api_obj.get("file_path", ""),
        }
    if "api_class_variable_signature" in api_obj:
        return {
            "function_signature": api_obj.get("api_class_variable_signature", ""),
            "docstring": api_obj.get("api_class_variable_docstring", ""),
            "source_code": api_obj.get("api_class_variable_source_code", ""),
            "file_path": api_obj.get("file_path", ""),
        }
    return {
        "function_signature": "",
        "docstring": "",
        "source_code": "",
        "file_path": api_obj.get("file_path", ""),
    }


def _ensure_build_cache_repo(project_dir: Path, build_cache_dir: Path) -> None:
    if build_cache_dir.exists() and (build_cache_dir / ".git").exists():
        return
    build_cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if build_cache_dir.exists() and not (build_cache_dir / ".git").exists():
        raise RuntimeError(f"build-cache dir exists but is not a git repo: {build_cache_dir}")
    r = _run(
        ["git", "clone", "--shared", str(project_dir), str(build_cache_dir)],
        cwd=build_cache_dir.parent,
        timeout_s=1800,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git clone --shared failed: {r.stderr.strip()}")


def _build_and_test_repo_for_instance(
    repo: str,
    build_cache_dir: Path,
    *,
    do_build: bool,
    do_test: bool,
    verbose: bool,
) -> Tuple[bool, List[str]]:
    msgs: List[str] = []
    ok = True

    if do_build:
        build_cmd = MAP_JAVA_REPO_TO_BUILD.get(repo, "")
        if build_cmd:
            r = _run_shell(build_cmd, cwd=build_cache_dir, timeout_s=7200)
            if r.returncode != 0:
                ok = False
                msgs.append("build_failed")
                if verbose:
                    log = _cache_path_for_project(build_cache_dir, "repo_build_err")
                    try:
                        log.write_text(
                            (r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""),
                            encoding="utf-8",
                        )
                        msgs.append(f"build_log={log}")
                    except Exception:
                        pass
        else:
            msgs.append("build_cmd_missing")

    if do_test:
        test_cmd = MAP_JAVA_REPO_TO_TEST.get(repo, "")
        if test_cmd:
            r = _run_shell(test_cmd, cwd=build_cache_dir, timeout_s=7200)
            if r.returncode != 0:
                ok = False
                msgs.append("test_failed")
                if verbose:
                    log = _cache_path_for_project(build_cache_dir, "repo_test_err")
                    try:
                        log.write_text(
                            (r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""),
                            encoding="utf-8",
                        )
                        msgs.append(f"test_log={log}")
                    except Exception:
                        pass
        else:
            msgs.append("test_cmd_missing")
    return ok, msgs


def _extract_for_instance(inst: Instance) -> Tuple[str, bool, str]:
    project_dir = _repo_version_to_project_dir(inst.repo, inst.version)
    if not project_dir.exists():
        return inst.instance_id, False, f"project dir not found: {project_dir}"

    api_lib_path = API_LIB_DIR / f"{inst.instance_id}_source_code_apis.json"
    if not api_lib_path.exists():
        return inst.instance_id, False, f"api library not found: {api_lib_path}"

    out_path = OUT_CALL_DIR / f"{inst.instance_id}.json"
    if out_path.exists() and not FORCE_RERUN:
        return inst.instance_id, True, "already exists"

    cache_key = f"{inst.instance_id}__{inst.base_commit}__{TOOL_VERSION}"
    cache_path = CACHE_DIR / f"{cache_key}__calls.json"
    if cache_path.exists() and not out_path.exists() and not FORCE_RERUN:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(cache_path.read_bytes())
        return inst.instance_id, True, "cache hit"

    try:
        _checkout_base(project_dir, inst.base_commit)
    except Exception as e:
        return inst.instance_id, False, f"base_commit checkout failed: {e}"

    rel_target_fp = _norm_rel_path(inst.file_path)
    target_file = project_dir / rel_target_fp if rel_target_fp else None

    key_to_api_id = _load_api_key_map(api_lib_path)
    api_by_key, api_by_id = _load_api_objs(api_lib_path)

    build_cache_dir = _repo_version_commit_to_build_cache_dir(inst.repo, inst.version, inst.base_commit)
    try:
        _ensure_build_cache_repo(project_dir, build_cache_dir)
        _git_hard_reset_clean_x(build_cache_dir)
        _checkout_base(build_cache_dir, inst.base_commit)
    except Exception as e:
        if VERBOSE:
            print(f"[build-cache] WARN prepare failed: {e}")
    source_roots = _merge_build_cache_source_roots(_guess_source_roots(project_dir), build_cache_dir)

    if DO_VERIFY_BUILD:
        ok, msgs = _build_and_test_repo_for_instance(
            inst.repo,
            build_cache_dir,
            do_build=True,
            do_test=False,
            verbose=VERBOSE,
        )
        if not ok:
            if VERBOSE:
                print(f"[build-cache] WARN build failed: {msgs}")

    # Candidate selection (same as old): import-overlap around target file(s)
    target_files: List[Path] = []
    if target_file and target_file.exists() and target_file.is_file():
        target_files.append(target_file)

    if not target_files and rel_target_fp:
        base = Path(rel_target_fp).name
        if base:
            matches = [p for p in project_dir.rglob(base) if p.is_file()]
            if matches:
                matches_rel: List[Tuple[str, Path]] = []
                for p in matches:
                    rel = str(p.relative_to(project_dir)).replace("\\", "/")
                    matches_rel.append((rel, p))
                matches_rel.sort(key=lambda x: x[0])
                picked: Optional[Path] = None
                for rel, p in matches_rel:
                    if rel.endswith(rel_target_fp):
                        picked = p
                        break
                if picked is None:
                    picked = matches_rel[0][1]
                target_files.append(picked)

    candidate_files, overlap_report = _compute_import_overlap_report(
        project_dir, target_files=target_files
    )

    if SHOW_IMPORT_OVERLAP:
        report_path = OUT_CALL_DIR / f"{inst.instance_id}__import_overlap.json"
        OUT_CALL_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(overlap_report, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    if MAX_FILES and MAX_FILES > 0:
        candidate_files = candidate_files[:MAX_FILES]

    # Build classpath (B strategy): always attempt to build module/reactor when unresolved occurs.
    module_dir = _find_nearest_pom_dir(project_dir, rel_target_fp) if _is_maven_project(project_dir) and rel_target_fp else project_dir
    module_rel = _module_dir_rel_to_project(project_dir, module_dir)

    dep_jars = _guess_dependency_jars(project_dir, rel_file_path=(rel_target_fp or ""), verbose=VERBOSE)
    classpath_entries: List[str] = list(dep_jars)

    # Include any existing build-cache outputs.
    for j in _collect_project_target_jars(build_cache_dir):
        if j not in classpath_entries:
            classpath_entries.append(j)
    for j in _collect_gradle_lib_jars(build_cache_dir):
        if j not in classpath_entries:
            classpath_entries.append(j)
    for c in _guess_classpath_entries(build_cache_dir):
        if c not in classpath_entries:
            classpath_entries.append(c)

    # Force build attempts (B): module build + reactor build where applicable.
    if _is_maven_project(project_dir):
        _ensure_maven_module_built(build_cache_dir, module_rel, verbose=VERBOSE)
        _ensure_maven_reactor_built(build_cache_dir, module_rel, verbose=VERBOSE)
        for j in _collect_project_target_jars(build_cache_dir):
            if j not in classpath_entries:
                classpath_entries.append(j)

    if _is_gradle_project(project_dir) and not _is_maven_project(project_dir):
        _ensure_gradle_module_built(build_cache_dir, module_rel, verbose=VERBOSE)
        for j in _collect_gradle_lib_jars(build_cache_dir):
            if j not in classpath_entries:
                classpath_entries.append(j)

    grouped: Dict[str, Dict[str, Any]] = {}
    grouped_api_ids: Dict[str, set] = {}

    extracted_edges_total = 0
    extracted_with_callee_total = 0
    kept_edges_total = 0
    skipped_missing_caller_total = 0
    skipped_missing_caller_sample: List[str] = []
    unmatched_callee_keys: List[str] = []

    for idx_f, fpath in enumerate(candidate_files):
        rel_path = str(fpath.relative_to(project_dir)).replace("\\", "/")
        if VERBOSE and (idx_f % max(1, PRINT_EVERY_N_FILES) == 0):
            print(f"[{inst.instance_id}] analyzing_file {idx_f+1}/{len(candidate_files)} {rel_path}")

        try:
            content = fpath.read_bytes()
            file_hash = hashlib.sha256(content).hexdigest()[:16]
        except Exception:
            file_hash = ""

        cache_repo = inst.repo.replace("/", "__")
        cache_dir = CALL_FILE_CACHE_DIR / cache_repo / str(inst.version) / str(inst.base_commit)
        rel_hash = hashlib.sha256(rel_path.encode("utf-8", errors="ignore")).hexdigest()[:16]
        cache_path_file = cache_dir / f"{rel_hash}__{file_hash}.json"

        extracted: List[Dict[str, Any]] = []
        if file_hash and cache_path_file.exists() and not FORCE_RERUN:
            try:
                extracted = json.loads(cache_path_file.read_text(encoding="utf-8"))
            except Exception:
                extracted = []

        if not extracted:
            extracted = _run_java_call_extractor(
                fpath,
                rel_path,
                source_roots,
                classpath_entries,
                timeout_s=300,
                verbose=VERBOSE,
            )
            if file_hash:
                cache_dir.mkdir(parents=True, exist_ok=True)
                try:
                    cache_path_file.write_text(
                        json.dumps(extracted, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:
                    pass

        if not extracted:
            continue

        extracted_edges_total += len(extracted)

        for e in extracted:
            caller_key = e.get("caller_api_key", "")
            callee_key = e.get("callee_api_key", "")
            if not callee_key:
                continue
            extracted_with_callee_total += 1
            if callee_key not in key_to_api_id:
                if len(unmatched_callee_keys) < 20:
                    unmatched_callee_keys.append(callee_key)
                continue
            callee_api_id = key_to_api_id.get(callee_key, "")
            if not caller_key:
                continue

            if caller_key not in grouped:
                caller_api_obj = api_by_key.get(caller_key, {})
                if not caller_api_obj:
                    skipped_missing_caller_total += 1
                    if len(skipped_missing_caller_sample) < 10:
                        skipped_missing_caller_sample.append(caller_key)
                    continue
                base = _caller_fields_from_api_obj(caller_api_obj)
                base["repo"] = inst.repo
                base["version"] = inst.version
                base["instance_id"] = inst.instance_id
                base["start_line"] = int(e.get("caller_start_line", -1) or -1)
                base["end_line"] = int(e.get("caller_end_line", -1) or -1)
                base["source_code_apis"] = []
                grouped[caller_key] = base
                grouped_api_ids[caller_key] = set()

            if caller_key not in grouped:
                continue

            if callee_api_id and callee_api_id not in grouped_api_ids[caller_key]:
                callee_api_obj = api_by_id.get(callee_api_id)
                if callee_api_obj:
                    grouped[caller_key]["source_code_apis"].append(callee_api_obj)
                    grouped_api_ids[caller_key].add(callee_api_id)
            kept_edges_total += 1

    items = list(grouped.values())
    items.sort(key=lambda x: (str(x.get("file_path", "")), str(x.get("function_signature", ""))))

    OUT_CALL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    debug_msg = (
        f"ok items={len(items)} files={len(candidate_files)} "
        f"extracted={extracted_edges_total} with_callee={extracted_with_callee_total} kept={kept_edges_total}"
    )
    debug_msg += f" base_commit={inst.base_commit}"
    if skipped_missing_caller_total > 0:
        debug_msg += f" skipped_missing_caller={skipped_missing_caller_total}"
    if extracted_with_callee_total > 0 and kept_edges_total == 0 and unmatched_callee_keys:
        debug_msg += f" unmatched_callee_key_sample={unmatched_callee_keys[:3]}"
    return inst.instance_id, True, debug_msg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testbed-root", type=Path, required=True)
    parser.add_argument("--build-cache-root", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--api-library-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--call-cache-dir", type=Path, required=True)
    parser.add_argument("--javaparser-dir", type=Path, required=True)
    parser.add_argument("--build-commands", type=Path, help="Optional JSON mapping repository names to build commands")
    parser.add_argument("--test-commands", type=Path, help="Optional JSON mapping repository names to test commands")
    parser.add_argument("--workspace-prefix", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--instance_id", default="")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--verify_build", action="store_true")
    parser.add_argument("--max_files", type=int, default=0)
    parser.add_argument("--force_rerun", action="store_true")
    parser.add_argument("--print_every_n_files", type=int, default=10)
    parser.add_argument("--max_edge_samples_per_file", type=int, default=3)
    parser.add_argument("--show_import_overlap", action="store_true")
    parser.add_argument("--import_overlap_topk", type=int, default=50)
    args = parser.parse_args()

    global TESTBED_JAVA_PROJECTS, TESTBED_JAVA_PROJECTS_BUILD_CACHE, HUMANEVO_JAVA_JSON
    global API_LIB_DIR, OUT_CALL_DIR, CACHE_DIR, CALL_FILE_CACHE_DIR
    global TOOLS_JAVAPARSER_DIR, JAVAPARSER_CP, WORKSPACE_PREFIX, MAX_WORKERS
    global MAP_JAVA_REPO_TO_BUILD, MAP_JAVA_REPO_TO_TEST
    TESTBED_JAVA_PROJECTS = args.testbed_root
    TESTBED_JAVA_PROJECTS_BUILD_CACHE = args.build_cache_root
    HUMANEVO_JAVA_JSON = args.instances
    API_LIB_DIR = args.api_library_dir
    OUT_CALL_DIR = args.output_dir
    CACHE_DIR = args.cache_dir
    CALL_FILE_CACHE_DIR = args.call_cache_dir
    TOOLS_JAVAPARSER_DIR = args.javaparser_dir
    JAVAPARSER_CP = f"{TOOLS_JAVAPARSER_DIR}/*:{TOOLS_JAVAPARSER_DIR}"
    WORKSPACE_PREFIX = args.workspace_prefix
    MAX_WORKERS = args.workers
    if MAX_WORKERS < 1:
        parser.error("--workers must be positive")
    if args.build_commands:
        MAP_JAVA_REPO_TO_BUILD = json.loads(args.build_commands.read_text(encoding="utf-8"))
    if args.test_commands:
        MAP_JAVA_REPO_TO_TEST = json.loads(args.test_commands.read_text(encoding="utf-8"))

    global VERBOSE, DO_VERIFY_BUILD, MAX_FILES, PRINT_EVERY_N_FILES, MAX_EDGE_SAMPLES_PER_FILE, SHOW_IMPORT_OVERLAP, IMPORT_OVERLAP_TOPK, FORCE_RERUN
    VERBOSE = bool(args.verbose)
    DO_VERIFY_BUILD = bool(args.verify_build)
    MAX_FILES = int(args.max_files)
    PRINT_EVERY_N_FILES = int(args.print_every_n_files)
    MAX_EDGE_SAMPLES_PER_FILE = int(args.max_edge_samples_per_file)
    SHOW_IMPORT_OVERLAP = bool(args.show_import_overlap)
    IMPORT_OVERLAP_TOPK = int(args.import_overlap_topk)
    FORCE_RERUN = bool(args.force_rerun)

    instances = _load_instances(HUMANEVO_JAVA_JSON)
    if args.instance_id:
        instances = [x for x in instances if x.instance_id == args.instance_id]
    elif DEBUG_ONLY_ONE_INSTANCE:
        chosen = [x for x in instances if x.instance_id == DEBUG_INSTANCE_ID]
        instances = chosen if chosen else instances[:1]

    ok = 0
    bad = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_extract_for_instance, inst) for inst in instances]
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
