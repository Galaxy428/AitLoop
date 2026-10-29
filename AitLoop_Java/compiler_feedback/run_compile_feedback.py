"""Java compiler-only feedback; testing and failure selection are external."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import common as c
from java_ast import JavaAst
from prompts import COMPILE_SYSTEM, build_compile_prompt


def repair_in_project(instance, original, source, method, context, project, command, env,
                      max_rounds, build_timeout, client_factory):
    path = Path(project) / instance['file_path']
    path.resolve().relative_to(Path(project).resolve())
    trace = {'instance_id': instance['instance_id'], 'started_at': c.timestamp(), 'rounds': [],
             'original_code_sha256': c.sha(original), 'template_sha256': c.sha(source),
             'test_invoked': False, 'gold_target_body_sent': False, 'command': command}
    started = time.monotonic()
    code, llm = original, None
    def compile_code(candidate):
        path.write_text(c.render_candidate(source, method, candidate), encoding='utf-8')
        return c.execute_build(command, project, env, build_timeout)
    result = compile_code(code)
    trace['initial_compile'] = result
    for round_number in range(1, max_rounds+1):
        if result['passed']: break
        if result['kind'] == 'timeout':
            raise RuntimeError('Compiler timed out; fix the environment before retrying')
        if llm is None: llm = client_factory()
        prompt = build_compile_prompt(code, instance, context, result)
        detail = {'round': round_number, 'code_before': code, 'compile_before': result, 'prompt': prompt}
        response = llm.complete(prompt, COMPILE_SYSTEM)
        revised = c.strip_code_fences(response)
        detail.update(response=response, code_after=revised)
        if not revised.strip() or revised == code:
            detail['stopped_without_new_code'] = True; trace['rounds'].append(detail); break
        code = revised; result = compile_code(code)
        detail['compile_after'] = result; trace['rounds'].append(detail)
    if result['kind'] == 'timeout':
        raise RuntimeError('Compiler timed out; fix the environment before retrying')
    trace.update(final_code=code, final_compile=result, changed=code != original,
                 status='compiled' if result['passed'] else 'compile_failed',
                 finished_at=c.timestamp(), duration_seconds=time.monotonic()-started)
    return trace


TERMINAL_STATUSES = {'compiled', 'compile_failed', 'skipped'}


def publication_codes(generated, results):
    original = {row['instance_id']: row['code'] for row in generated}
    if set(results) != set(original):
        raise ValueError('Publication requires exactly one result for every generated instance')
    unknown = {trace.get('status') for trace in results.values()} - TERMINAL_STATUSES
    if unknown:
        raise ValueError(f'Publication contains unknown statuses: {sorted(unknown, key=str)}')
    fallback_ids = sorted(key for key, trace in results.items() if trace['status'] == 'skipped')
    changes = {}
    for key, trace in results.items():
        if trace['status'] in {'compiled', 'compile_failed'}:
            code = trace.get('final_code')
            if not isinstance(code, str) or not code.strip():
                raise ValueError(f'Compiled result lacks final_code: {key}')
            changes[key] = code
        else:
            changes[key] = original[key]
    return changes, fallback_ids


def publication_summary(instances, generated, results, skipped, recovered=False):
    changes, fallback_ids = publication_codes(generated, results)
    original = {row['instance_id']: row['code'] for row in generated}
    summary = {
        'instances': len(instances),
        'statuses': dict(Counter(trace['status'] for trace in results.values())),
        'changed_instances': sum(changes[key] != original[key] for key in changes),
        'attempted_changed_instances': sum(bool(trace.get('changed')) for trace in results.values()),
        'model_rounds': sum(len(trace.get('rounds', [])) for trace in results.values()),
        'fallback_to_initial_count': len(fallback_ids),
        'fallback_to_initial_ids': fallback_ids,
        'completed_with_fallbacks': bool(fallback_ids),
        'skipped_ids': sorted(skipped),
        'test_invoked': False,
        'recovered_from_existing_traces': recovered,
    }
    return changes, summary


def publish_existing_fallbacks(args, instances, generated, skipped):
    """Finalize a prior full trace set without constructing ASTs, building, or calling a model."""
    with c.run_lock(args.output_dir) as output:
        manifest_path = output / 'input_manifest.json'
        if not manifest_path.is_file():
            raise ValueError('Existing run lacks input_manifest.json')
        manifest = json.loads(manifest_path.read_text())
        expected_hashes = {
            'instances_sha': c.sha(Path(args.instances).read_bytes()),
            'generated_sha': c.sha(Path(args.generated).read_bytes()),
        }
        for field, expected in expected_hashes.items():
            if manifest.get(field) != expected:
                raise ValueError(f'Existing run {field} does not match current input')
        trace_dir = output / 'instance_traces'
        expected_ids = {row['instance_id'] for row in generated}
        trace_paths = {path.stem: path for path in trace_dir.glob('*.json')}
        if set(trace_paths) != expected_ids:
            missing = sorted(expected_ids - set(trace_paths))
            extra = sorted(set(trace_paths) - expected_ids)
            raise ValueError(f'Existing trace set mismatch; missing={missing}, extra={extra}')
        results = {}
        for key, path in trace_paths.items():
            trace = json.loads(path.read_text())
            if trace.get('instance_id') != key:
                raise ValueError(f'Trace instance ID does not match filename: {path}')
            results[key] = trace
        changes, summary = publication_summary(instances, generated, results, skipped, recovered=True)
        c.finish_run(output, generated, changes, summary, skipped)
        print(f'Published {len(generated)} records from existing traces; '
              f'{summary["fallback_to_initial_count"]} fell back to initial generated code.', flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--instances', required=True)
    p.add_argument('--generated', required=True)
    p.add_argument('--source-root', required=True)
    p.add_argument('--sdk-root', required=True)
    p.add_argument('--java-home', required=True)
    p.add_argument('--parser-jar', required=True)
    p.add_argument('--ast-cache-dir', required=True)
    p.add_argument('--build-profiles', default=str(Path(c.__file__).with_name('build_profiles.json')))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--skip-instances', default=str(Path(__file__).with_name('skipped_instances.json')))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--online', action='store_true', help='Allow Maven/Gradle to download build dependencies')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--publish-existing-fallbacks', action='store_true',
                   help='Publish complete output from existing traces; run no builds or models')
    mode = p.add_mutually_exclusive_group(); mode.add_argument('--resume', action='store_true'); mode.add_argument('--overwrite', action='store_true')
    c.add_model_args(p)
    args = p.parse_args(argv)
    if args.workers < 1 or args.max_rounds < 0: p.error('invalid workers/rounds')
    return args


def main(argv=None):
    args = parse_args(argv)
    instances, generated = c.checked_input(args.instances, args.generated)
    skipped = c.skipped_ids(args.skip_instances, {x['instance_id'] for x in instances})
    if args.publish_existing_fallbacks:
        if args.preflight:
            raise ValueError('--publish-existing-fallbacks cannot be combined with --preflight')
        return publish_existing_fallbacks(args, instances, generated, skipped)
    active = [x for x in instances if x['instance_id'] not in skipped]
    if not args.preflight:
        missing = c.missing_base_commits(active, args.source_root)
        if missing:
            raise RuntimeError('Missing exact base commits; no artifacts overwritten or models called: ' + json.dumps(missing))
    ast = JavaAst(args.java_home, args.parser_jar, cache_dir=args.ast_cache_dir)
    if args.preflight:
        errors, resolved_paths = [], []
        for index, instance in enumerate(active, 1):
            try:
                resolved, source, method, parsed = c.prepare_module(instance, args.source_root, ast)
                repo = Path(args.source_root) / c.environment_name(instance)
                c.build_command(repo, resolved['file_path'], c.build_profile(instance, args.build_profiles), args.sdk_root, not args.online)
                resolved_paths.append({'instance_id': instance['instance_id'], 'path': resolved['file_path'], 'method': method['name']})
            except Exception as exc:
                errors.append({'instance_id': instance['instance_id'], 'error': str(exc)})
            if index % 25 == 0: print(f'preflight {index}/{len(active)}', flush=True)
        print(json.dumps({'instances': len(instances), 'errors': errors, 'resolved': len(resolved_paths),
                          'skipped_ids': sorted(skipped), 'build_execution_performed': False}, indent=2))
        return int(bool(errors))
    config = {k: v for k, v in vars(args).items()
              if k not in ('resume', 'overwrite', 'preflight', 'publish_existing_fallbacks', 'workers')}
    config.update(version=c.VERSION, implementation_sha=c.implementation_sha(), instances_sha=c.sha(Path(args.instances).read_bytes()),
                  generated_sha=c.sha(Path(args.generated).read_bytes()), profiles_sha=c.sha(Path(args.build_profiles).read_bytes()),
                  skipped_sha=c.sha(Path(args.skip_instances).read_bytes()),
                  prompt_sha=c.sha(COMPILE_SYSTEM))
    fingerprint = c.object_sha(config)
    code_map = {r['instance_id']: r['code'] for r in generated}
    with c.run_lock(args.output_dir) as output:
        if any(Path(path).resolve().is_relative_to(output.resolve()) for path in (args.generated, args.instances, args.build_profiles)):
            raise ValueError('Input files must be outside the output directory')
        c.begin_run(output, config, args.resume, args.overwrite)
        traces = output / 'instance_traces'; traces.mkdir(exist_ok=True)
        def worker(instance):
            key = instance['instance_id']; trace_file = traces / (key+'.json')
            if args.resume and trace_file.exists():
                cached = json.loads(trace_file.read_text())
                if cached.get('fingerprint') == fingerprint and cached.get('status') in ('compiled', 'compile_failed'):
                    return cached
            resolved, source, method, parsed = c.prepare_module(instance, args.source_root, ast)
            context, target = c.context_and_target(resolved, source, method, parsed)
            profile = c.build_profile(instance, args.build_profiles)
            with c.project_copy(resolved, args.source_root) as project:
                if (project / resolved['file_path']).read_text(encoding='utf-8') != source:
                    raise ValueError('Isolated build source differs from resolved template')
                command, env = c.build_command(project, resolved['file_path'], profile, args.sdk_root, not args.online)
                trace = repair_in_project(resolved, code_map[key], source, method, context, project, command, env,
                                          args.max_rounds, profile['timeout'], lambda: c.client(args))
            trace.update(resolved_file_path=resolved['file_path'], target=target)
            trace['fingerprint'] = fingerprint; c.atomic_write_json(trace_file, trace); return trace
        results = {key: {'instance_id': key, 'status': 'skipped', 'changed': False, 'rounds': [],
                         'final_code': code_map[key], 'skip_reason': 'user_requested; missing exact base commit',
                         'fingerprint': fingerprint, 'test_invoked': False} for key in skipped}
        for key, trace in results.items(): c.atomic_write_json(traces / (key+'.json'), trace)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(worker, x) for x in active]):
                    trace = future.result(); results[trace['instance_id']] = trace
                    print(f"compile {len(results)}/{len(instances)} {trace['instance_id']} {trace['status']}", flush=True)
            changes, summary = publication_summary(instances, generated, results, skipped)
            c.finish_run(output, generated, changes, summary, skipped)
        except BaseException as exc:
            c.atomic_write_json(output / 'run_state.json', {'status': 'failed', 'error': str(exc), 'finished_at': c.timestamp()}); raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
