"""Validate Java compiler-feedback output and hand it to the H1/H2 API pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as c


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-run-dir', required=True)
    parser.add_argument('--instances', required=True,
                        help='Manually maintained post-compilation failed-instance JSON')
    parser.add_argument('--final-instances', required=True)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--overwrite', action='store_true')
    c.add_model_args(parser)
    args = parser.parse_args(argv)
    if (args.workers < 1 or args.h1_top_k < 1
            or not 0 <= args.h1_full_source_top_k <= args.h1_top_k
            or min(args.timeout, args.retries, args.max_tokens) < 1):
        parser.error('invalid workers/H1 limits')
    return args


def validate_handoff(args):
    upstream = Path(args.compile_run_dir)
    if upstream.resolve() == Path(args.output_dir).resolve():
        raise ValueError('API output must be separate from compile output')
    state = json.loads((upstream / 'run_state.json').read_text())
    generated_path = upstream / 'revised_code.jsonl'
    if state.get('status') != 'completed':
        raise ValueError('Compile stage is not completed')
    if state.get('output_sha256') != c.sha(generated_path.read_bytes()):
        raise ValueError('Compile output hash mismatch')
    full, generated = c.checked_input(args.final_instances, generated_path)
    if len(generated) != state.get('records'):
        raise ValueError('Compile record count mismatch')
    selected = c.records(args.instances)
    metadata = {row['instance_id']: row for row in full}
    if not {row['instance_id'] for row in selected}.issubset(metadata):
        raise ValueError('Manual failure set contains unknown IDs')
    return generated_path, generated, [{**metadata[row['instance_id']], **row} for row in selected]


def pipeline_argv(args, generated_path):
    result = [
        '--instances', args.instances,
        '--final-instances', args.final_instances,
        '--generated', str(generated_path),
        '--input-origin', 'after_compile_feedback',
        '--manual-failures-only',
        '--source-root', args.source_root,
        '--api-library-dir', args.api_library_dir,
        '--internal-usage-dir', args.internal_usage_dir,
        '--output-dir', args.output_dir,
        '--skip-instances', args.skip_instances,
        '--java-home', args.java_home,
        '--parser-jar', args.parser_jar,
        '--ast-cache-dir', args.ast_cache_dir,
        '--workers', str(args.workers),
        '--h1-top-k', str(args.h1_top_k),
        '--h1-full-source-top-k', str(args.h1_full_source_top_k),
        '--model', args.model,
        '--base-url', args.base_url,
        '--timeout', str(args.timeout),
        '--retries', str(args.retries),
        '--temperature', str(args.temperature),
        '--max-tokens', str(args.max_tokens),
        '--reasoning-effort', args.reasoning_effort,
    ]
    if args.disable_thinking:
        result.append('--disable-thinking')
    if args.preflight:
        result.append('--preflight')
    elif args.resume:
        result.append('--resume')
    elif args.overwrite:
        result.append('--overwrite')
    return result


def main(argv=None):
    args = parse_args(argv)
    generated_path, generated, selected = validate_handoff(args)
    print(f'Compile input: {generated_path}; manual failures: {len(selected)}; '
          f'final records: {len(generated)}', flush=True)
    from pipeline import main as run_pipeline
    return run_pipeline(pipeline_argv(args, generated_path))


if __name__ == '__main__':
    raise SystemExit(main())
