"""Shared Java feedback paths, isolated source reconstruction and build commands."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import subprocess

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
                             max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                             disable_thinking=args.disable_thinking)


def add_model_args(parser):
    parser.add_argument('--model', required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--max-tokens', type=int, default=64000)
    parser.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'max'], default='low')
    parser.add_argument('--disable-thinking', action='store_true')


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
    source = load_template(instance, source_root)
    method, parsed = target_method(ast, source, instance)
    return {**instance, 'func_name': method['signature']}, source, method, parsed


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
