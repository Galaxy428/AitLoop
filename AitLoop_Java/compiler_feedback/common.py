"""Shared Java feedback paths, isolated source reconstruction and build commands."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import tempfile
import textwrap
import time

from runtime import (FeedbackLLMClient, atomic_write_json, atomic_write_jsonl,
                     environment_name, load_template, records, sha,
                     strip_code_fences, timestamp)

VERSION = 'java-compiler-only-tfidf-h1h2-v1'


def object_sha(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False))


def implementation_sha():
    root = Path(__file__).resolve().parent
    paths = [path for suffix in ('*.py', '*.java', '*.gradle', '*.json') for path in root.glob(suffix)]
    return object_sha({path.name: sha(path.read_bytes()) for path in sorted(paths)})


def client(args):
    return FeedbackLLMClient(model=args.model, base_url=args.base_url,
                             timeout=args.timeout, max_retries=args.retries, temperature=args.temperature,
                             max_tokens=64000, reasoning_effort='low')


def add_model_args(parser):
    parser.add_argument('--model', required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--temperature', type=float, default=0.1)


def checked_input(instances_path, generated_path):
    instances, generated = records(instances_path), records(generated_path)
    if not instances or {x['instance_id'] for x in instances} != {x['instance_id'] for x in generated}:
        raise ValueError('Full instance and generated ID sets must match')
    if any(not isinstance(x.get('code'), str) or not x['code'].strip() for x in generated):
        raise ValueError('All generated records require nonempty code')
    return instances, generated


def skipped_ids(path, allowed_ids):
    values = json.loads(Path(path).read_text())
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError('Skip configuration must be a JSON list of instance IDs')
    selected = set(values)
    if selected - set(allowed_ids): raise ValueError('Skip configuration contains unknown IDs')
    return selected


def missing_base_commits(instances, source_root):
    available, missing = {}, []
    for instance in instances:
        key = (environment_name(instance), instance['base_commit'])
        if key not in available:
            repo = Path(source_root) / key[0]
            available[key] = repo.is_dir() and subprocess.run(
                ['git', 'cat-file', '-e', key[1]+'^{commit}'], cwd=repo,
                capture_output=True, timeout=30).returncode == 0
        if not available[key]:
            missing.append({'instance_id': instance['instance_id'], 'repo': instance['repo'], 'base_commit': instance['base_commit']})
    return missing


def signature_method(ast, signature):
    parsed = ast.parse(signature.rstrip().rstrip(';{').rstrip() + ' {}')
    if parsed['parse_error'] or len(parsed['methods']) != 1:
        raise ValueError('Cannot parse the target Java signature')
    return parsed['methods'][0]


def target_method(ast, source, instance):
    parsed = ast.parse(source, 'file')
    if parsed['parse_error']:
        raise ValueError('Template parse failed: ' + parsed['parse_error'])
    try:
        expected = signature_method(ast, instance['func_name'])
    except ValueError:
        expected = None
    candidates = [m for m in parsed['methods'] if expected and m['name'] == expected['name']]
    if candidates:
        types = [p['type'].replace(' ', '') for p in expected['parameters']]
        typed = [m for m in candidates if [p['type'].replace(' ', '') for p in m['parameters']] == types]
        if typed: candidates = typed
    else:
        # Dataset signatures can be truncated or have missing spaces. Match a
        # name suffix only against declarations already parsed by JavaParser.
        header = ''.join(instance['func_name'].split('(', 1)[0].split())
        candidates = [m for m in parsed['methods'] if header.endswith(m['name'])]
    start, end = int(instance['start_line']), int(instance['end_line'])
    bounded = [m for m in candidates if m['start'] <= start <= m['end'] or start <= m['start'] <= end]
    if bounded:
        candidates = bounded
    if len(candidates) != 1:
        raise ValueError(f'Target Java method is missing or ambiguous: {instance["func_name"]}')
    return candidates[0], parsed


def prepare_module(instance, source_root, ast):
    missing = missing_base_commits([instance], source_root)
    if missing:
        raise RuntimeError('Exact base commit unavailable locally: ' + json.dumps(missing[0]))
    try:
        source = load_template(instance, source_root)
        method, parsed = target_method(ast, source, instance)
        return {**instance, 'func_name': method['signature']}, source, method, parsed
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as initial:
        stats = subprocess.run(['git', 'apply', '--numstat', '-z', '-'], input=instance['patch'].encode(),
                               capture_output=True, check=True, timeout=60).stdout
        found = []
        for row in stats.split(b'\0'):
            if not row:
                continue
            path = row.split(b'\t', 2)[2].decode()
            if not path.endswith('.java') or path == instance['file_path'] or '/test/' in path:
                continue
            try:
                resolved = {**instance, 'file_path': path}
                source = load_template(resolved, source_root)
                method, parsed = target_method(ast, source, resolved)
                found.append(({**resolved, 'func_name': method['signature']}, source, method, parsed))
            except (ValueError, FileNotFoundError, subprocess.CalledProcessError):
                continue
        if len(found) != 1:
            raise ValueError(f'Cannot uniquely restore Java target: {initial}') from initial
        return found[0]


def context_and_target(instance, source, method, parsed):
    lines = source.splitlines()
    start, end = method['start'], method['end']
    target = {'name': method['name'], 'signature': instance['func_name'],
              'parameters': [p['name'] for p in method['parameters']],
              'required_parameters': [p['name'] for p in method['parameters'] if p['varargs'] != 'true'],
              'file_path': instance['file_path'], 'module': parsed['module'], 'class': method['owner'],
              'decorators': method['decorators'], 'kind': 'constructor' if method['constructor'] == 'true' else 'class_method',
              'docstring': instance.get('docstring_detail') or instance.get('docstring_brief', ''),
              'repo': instance['repo'], 'version': instance['version']}
    context = {'target_name': method['name'], 'target_indent': method['column'],
               'source_before_target': '\n'.join(lines[max(0, start-21):start-1]),
               'source_after_target': '\n'.join(lines[end:end+20]), 'target_body_omitted': True,
               'imports': parsed['imports'], 'owner': method['owner'],
               'same_scope_signatures': [m['signature'] for m in parsed['methods']
                                         if m is not method and m['owner'] == method['owner']][:30]}
    return context, target


def render_candidate(source, method, code):
    lines = source.splitlines(keepends=True)
    start = sum(len(line) for line in lines[:method['start']-1]) + method['column']
    end = sum(len(line) for line in lines[:method['end']-1]) + method['end_column']
    candidate_lines = textwrap.dedent(code).strip('\n').splitlines()
    candidate = ('\n' + ' ' * method['column']).join(candidate_lines)
    return source[:start] + candidate + source[end:]


def build_profile(instance, path):
    config = json.loads(Path(path).read_text())
    return {**config['defaults'], **config.get('repositories', {}).get(instance['repo'], {}),
            **config.get('versions', {}).get(environment_name(instance), {}),
            **config.get('instances', {}).get(instance['instance_id'], {})}


def build_command(project, relative_target, profile, sdk_root, offline=True):
    project, sdk = Path(project), Path(sdk_root)
    java_home = sdk / 'java' / profile['java']
    if not (java_home / 'bin/javac').is_file():
        raise FileNotFoundError(f'Missing JDK: {java_home}')
    target = project / relative_target
    module = target.parent
    marker = 'pom.xml' if profile['tool'] == 'maven' else 'build.gradle'
    while module != project and not (module / marker).exists() and not (module / (marker + '.kts')).exists():
        module = module.parent
        if project not in (module, *module.parents):
            raise ValueError('Target is outside build root')
    relative_module = module.relative_to(project).as_posix()
    if profile['tool'] == 'maven':
        if not (project / 'pom.xml').is_file():
            raise ValueError('Maven root pom.xml is missing')
        executable = sdk / 'maven' / profile.get('maven', '3.8.8') / 'bin/mvn'
        command = [str(executable), '-B', '-DskipTests', '-Dmaven.test.skip=true',
                   '-Dcheckstyle.skip=true', '-Dmaven.javadoc.skip=true', '-Dspotless.skip=true']
        if offline: command.append('-o')
        if relative_module != '.': command += ['-pl', relative_module, '-am']
        command += ['compile']
    elif profile['tool'] == 'gradle':
        executable = sdk / 'gradle' / profile['gradle'] / 'bin/gradle'
        module_name = profile.get('module', relative_module.replace('/', ':'))
        task = 'compileJava' if module_name == '.' else ':' + module_name.strip(':') + ':compileJava'
        command = [str(executable), '--no-daemon', '--console=plain',
                   '--init-script', str(Path(__file__).with_name('NoTests.gradle'))]
        if offline: command.append('--offline')
        command += [task, '-x', 'test']
    else:
        raise ValueError('Only Maven and Gradle compilation profiles are supported')
    if not executable.is_file():
        raise FileNotFoundError(f'Missing build tool: {executable}')
    env = {**os.environ, 'JAVA_HOME': str(java_home), 'PATH': str(java_home / 'bin') + os.pathsep + os.environ.get('PATH', '')}
    return command, env


def execute_build(command, project, env, timeout):
    started = time.monotonic()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(command, cwd=project, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            process.wait(timeout=timeout)
            kind = 'compile'
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait(); kind = 'timeout'
        stdout.seek(0); stderr.seek(0)
        output, error = stdout.read().decode('utf-8', errors='replace'), stderr.read().decode('utf-8', errors='replace')
    return {'passed': kind == 'compile' and process.returncode == 0, 'returncode': process.returncode,
            'stdout': output, 'stderr': error, 'kind': kind, 'command': command,
            'duration_seconds': time.monotonic()-started}


@contextlib.contextmanager
def project_copy(instance, source_root):
    repo = Path(source_root) / environment_name(instance)
    with tempfile.TemporaryDirectory(prefix='java-feedback-project-') as temp:
        subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(repo), temp],
                       capture_output=True, text=True, timeout=120, check=True)
        subprocess.run(['git', 'checkout', '--detach', instance['base_commit']], cwd=temp,
                       capture_output=True, text=True, timeout=120, check=True)
        subprocess.run(['git', 'apply', '--whitespace=nowarn', '-'], cwd=temp,
                       input=instance['patch'], text=True, capture_output=True, timeout=60, check=True)
        yield Path(temp)


@contextlib.contextmanager
def run_lock(output):
    import fcntl
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield output


def begin_run(output, manifest, resume=False, overwrite=False):
    path = output / 'input_manifest.json'
    if resume and overwrite: raise ValueError('resume and overwrite cannot be combined')
    if path.exists() and not overwrite:
        if not resume or json.loads(path.read_text()) != manifest:
            raise ValueError('Existing run requires resume with identical inputs/config, or overwrite')
    elif not overwrite and any(p.name not in ('.run.lock', 'run_transcript.log') for p in output.iterdir()):
        raise ValueError('Output directory is not empty')
    atomic_write_json(output / 'run_state.json', {'status': 'running', 'started_at': timestamp()})
    if overwrite:
        for name in ('revised_code.jsonl', 'summary.json', 'evidence.jsonl', 'diagnosis_traces.jsonl', 'repair_traces.jsonl'):
            (output / name).unlink(missing_ok=True)
        for name in ('instance_traces', 'evidence_traces', 'diagnosis_traces', 'repair_traces'):
            directory = output / name
            if directory.exists() and directory.resolve().parent != output.resolve():
                raise ValueError('Trace directory escapes run directory')
            for p in directory.glob('*.json'): p.unlink()
    atomic_write_json(path, manifest)


def finish_run(output, generated, changes, summary, skipped=()):
    revised = [{**row, 'code': changes.get(row['instance_id'], row['code'])} for row in generated]
    for row in revised:
        if row['instance_id'] in skipped:
            row.update(feedback_status='skipped', feedback_skip_reason='user_requested; original code carried forward')
    atomic_write_jsonl(output / 'revised_code.jsonl', revised)
    atomic_write_json(output / 'summary.json', summary)
    atomic_write_json(output / 'run_state.json', {'status': 'completed', 'finished_at': timestamp(),
                      'records': len(revised), 'output_sha256': sha((output / 'revised_code.jsonl').read_bytes()),
                      'message': 'Processing complete; run tests manually before constructing a failure set.'})
