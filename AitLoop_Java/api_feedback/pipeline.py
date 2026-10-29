"""Java TF-IDF H1/H2 evidence, diagnosis, and repair pipeline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import common as c
from java_ast import JavaAst
import prompts as p
from evidence import build_evidence


def diagnose(evidence, llm):
    code, h1, h2 = evidence['original_code'], evidence['h1_evidence'], evidence['h2_evidence']
    refs = p.collect_evidence_refs(h1, h2)
    prompt = p.build_diagnosis_prompt(code, evidence['target'], h1, h2)
    response = llm.complete(prompt, p.DIAGNOSIS_SYSTEM)
    value, error = p.parse_diagnosis(response, code, refs)
    retry = ''
    if error:
        retry = llm.complete(p.build_diagnosis_format_retry_prompt(response, error), p.DIAGNOSIS_FORMAT_SYSTEM)
        value, error = p.parse_diagnosis(retry, code, refs)
    return {'instance_id': evidence['instance_id'], 'status': 'parse_error' if error else 'completed',
            'prompt': prompt, 'response': response, 'format_retry_response': retry, 'parse_error': error,
            'model_diagnosis': value, 'decision': value.get('decision', ''), 'patterns': value.get('patterns', []),
            'input_origin': 'after_compile_feedback', 'evidence_sha256': c.object_sha(evidence)}


def repair(evidence, diagnosis, llm_factory, ast):
    original = evidence['original_code']
    result = {'instance_id': evidence['instance_id'], 'code_before': original, 'code_after': original,
              'changed': False, 'repair_call_used': False, 'input_origin': 'after_compile_feedback',
              'diagnosis_sha256': c.object_sha(diagnosis)}
    if diagnosis['status'] != 'completed': return {**result, 'status': 'diagnosis_error'}
    if diagnosis['decision'] == 'retain': return {**result, 'status': 'completed'}
    model_diagnosis = diagnosis['model_diagnosis']
    selected = p.select_useful_evidence(model_diagnosis, evidence['h1_evidence'], evidence['h2_evidence'])
    prompt = p.build_repair_prompt(original, evidence['target'], model_diagnosis, selected)
    llm = llm_factory(); response = llm.complete(prompt, p.REPAIR_SYSTEM)
    value, error = p.parse_repair(response, evidence['target']['name'], model_diagnosis, selected['useful_refs'], ast)
    retry = ''
    if error:
        retry = llm.complete(p.build_repair_format_retry_prompt(response, error, evidence['target']['name']), p.REPAIR_FORMAT_SYSTEM)
        value, error = p.parse_repair(retry, evidence['target']['name'], model_diagnosis, selected['useful_refs'], ast)
    code = original if error else value['revised_code']
    return {**result, 'status': 'parse_error' if error else 'completed', 'repair_call_used': True,
            'code_after': code, 'changed': code != original, 'prompt': prompt, 'response': response,
            'format_retry_response': retry, 'parse_error': error, 'model_repair': value, 'useful_evidence': selected}


def load_inputs(args):
    full, generated = c.checked_input(args.final_instances, args.generated)
    selected = c.records(args.instances)
    if not {x['instance_id'] for x in selected}.issubset({x['instance_id'] for x in full}):
        raise ValueError('Manual failure set contains unknown IDs')
    metadata = {x['instance_id']: x for x in full}
    return generated, [{**metadata[x['instance_id']], **x} for x in selected]


def build_revised_records(generated, repairs):
    changes = {row['instance_id']: row['code_after'] for row in repairs}
    return [{**row, 'code': changes.get(row['instance_id'], row['code'])} for row in generated]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', required=True, help='Manually maintained post-compilation failed-instance JSON')
    parser.add_argument('--final-instances', required=True)
    parser.add_argument('--generated', required=True, help='Full generated-code JSON/JSONL, normally compile-stage revised_code.jsonl')
    parser.add_argument('--input-origin', default='original_generated_jsonl')
    parser.add_argument('--manual-failures-only', action='store_true')
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--api-library-dir', required=True)
    parser.add_argument('--internal-usage-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--skip-instances', default=str(Path(__file__).with_name('skipped_instances.json')))
    parser.add_argument('--java-home', required=True)
    parser.add_argument('--parser-jar', required=True)
    parser.add_argument('--ast-cache-dir', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--h1-top-k', type=int, default=20)
    parser.add_argument('--h1-full-source-top-k', type=int, default=5)
    parser.add_argument('--preflight', action='store_true')
    mode = parser.add_mutually_exclusive_group(); mode.add_argument('--resume', action='store_true'); mode.add_argument('--overwrite', action='store_true')
    c.add_model_args(parser)
    args = parser.parse_args(argv)
    if (args.workers < 1 or args.h1_top_k < 1
            or not 0 <= args.h1_full_source_top_k <= args.h1_top_k
            or min(args.timeout, args.retries, args.max_tokens) < 1):
        parser.error('invalid workers/H1 limits')
    return args


def main(argv=None):
    args = parse_args(argv)
    generated, instances = load_inputs(args)
    generated_path = Path(args.generated)
    skipped = c.skipped_ids(args.skip_instances, {x['instance_id'] for x in generated})
    requested_count = len(instances)
    instances = [x for x in instances if x['instance_id'] not in skipped]
    for instance in instances:
        for path in (Path(args.api_library_dir) / (instance['instance_id']+'_source_code_apis.json'),
                     Path(args.internal_usage_dir) / (instance['instance_id']+'.json')):
            if not path.is_file(): raise FileNotFoundError(path)
    print(f'Generated input: {generated_path}; selected feedback instances: {requested_count}; active: {len(instances)}; excluded: {sorted(skipped)}; final records: {len(generated)}', flush=True)
    if args.preflight: return 0
    config = {k: v for k, v in vars(args).items() if k not in ('resume', 'overwrite', 'preflight', 'workers')}
    config.update(version=c.VERSION, implementation_sha=c.implementation_sha(), generated_sha=c.sha(generated_path.read_bytes()),
                  instances_sha=c.sha(Path(args.instances).read_bytes()), final_sha=c.sha(Path(args.final_instances).read_bytes()),
                  skipped_sha=c.sha(Path(args.skip_instances).read_bytes()),
                  prompt_sha=c.sha(p.DIAGNOSIS_SYSTEM+p.REPAIR_SYSTEM))
    fingerprint = c.object_sha(config)
    with c.run_lock(args.output_dir) as output:
        if any(Path(path).resolve().is_relative_to(output.resolve()) for path in (args.instances, args.final_instances, generated_path)):
            raise ValueError('Input files must be outside output directory')
        c.begin_run(output, config, args.resume, args.overwrite)
        if not instances:
            c.finish_run(output, generated, {}, {'feedback_instances': 0, 'final_records': len(generated),
                         'skipped_ids': sorted(skipped), 'test_invoked': False}, skipped); return 0
        ast = JavaAst(args.java_home, args.parser_jar, cache_dir=args.ast_cache_dir)
        code_map = {x['instance_id']: x['code'] for x in generated}
        for directory in ('evidence_traces', 'diagnosis_traces', 'repair_traces'): (output / directory).mkdir(exist_ok=True)
        def cached_stage(stage, key, basis, compute, reusable=('completed',)):
            path = output / (stage+'_traces') / (key+'.json')
            if args.resume and path.exists():
                value = json.loads(path.read_text())
                if value.get('fingerprint') == fingerprint and value.get('basis') == basis and value.get('status') in reusable:
                    return value
            value = compute(); value.update(fingerprint=fingerprint, basis=basis); c.atomic_write_json(path, value); return value
        evidence, diagnoses, repairs = [], {}, {}
        try:
            for index, instance in enumerate(instances, 1):
                key = instance['instance_id']
                basis = c.object_sha({'code': code_map[key], 'instance': instance,
                                     'catalog': c.sha((Path(args.api_library_dir)/(key+'_source_code_apis.json')).read_bytes()),
                                     'usages': c.sha((Path(args.internal_usage_dir)/(key+'.json')).read_bytes())})
                ev = cached_stage('evidence', key, basis, lambda: build_evidence(instance, code_map[key], args.source_root,
                                   args.api_library_dir, args.internal_usage_dir, ast, args.h1_top_k, args.h1_full_source_top_k))
                evidence.append(ev); print(f'evidence {index}/{len(instances)} {key} completed', flush=True)
            c.atomic_write_jsonl(output / 'evidence.jsonl', evidence)
            def diagnosis_job(ev):
                return cached_stage('diagnosis', ev['instance_id'], c.object_sha(ev), lambda: diagnose(ev, c.client(args)))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for f in as_completed([pool.submit(diagnosis_job, ev) for ev in evidence]):
                    value = f.result(); diagnoses[value['instance_id']] = value
                    print(f"diagnosis {len(diagnoses)}/{len(instances)} {value['instance_id']} {value['status']}", flush=True)
            c.atomic_write_jsonl(output / 'diagnosis_traces.jsonl', [diagnoses[x['instance_id']] for x in instances])
            def repair_job(ev):
                key = ev['instance_id']; d = diagnoses[key]
                return cached_stage('repair', key, c.object_sha(d), lambda: repair(ev, d, lambda: c.client(args), ast))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for f in as_completed([pool.submit(repair_job, ev) for ev in evidence]):
                    value = f.result(); repairs[value['instance_id']] = value
                    print(f"repair {len(repairs)}/{len(instances)} {value['instance_id']} {value['status']}", flush=True)
            c.atomic_write_jsonl(output / 'repair_traces.jsonl', [repairs[x['instance_id']] for x in instances])
            summary = {'feedback_instances': len(instances), 'final_records': len(generated),
                       'carried_forward_compiled_instances': len(generated)-len(instances), 'skipped_ids': sorted(skipped),
                       'changed_instances': sum(x['changed'] for x in repairs.values()),
                       'diagnosis_statuses': dict(Counter(x['status'] for x in diagnoses.values())),
                       'repair_statuses': dict(Counter(x['status'] for x in repairs.values())),
                       'h1_strategy': 'tfidf_semantic_api_retrieval', 'h2_usage_source': 'indexed_internal_imports',
                       'test_invoked': False, 'post_repair_compilation': False, 'clone_detection_used': False}
            c.finish_run(output, generated, {k: v['code_after'] for k, v in repairs.items()}, summary, skipped)
        except BaseException as exc:
            c.atomic_write_json(output / 'run_state.json', {'status': 'failed', 'error': str(exc), 'finished_at': c.timestamp()}); raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
