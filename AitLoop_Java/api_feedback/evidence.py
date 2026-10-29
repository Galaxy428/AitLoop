"""Java H1 TF-IDF and H2 indexed API definitions/non-target usage examples."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import common as c

JAVA_WORDS = {'public', 'private', 'protected', 'static', 'final', 'void', 'new', 'throws',
              'throw', 'extends', 'implements', 'interface', 'package', 'boolean', 'int', 'long',
              'double', 'float', 'char', 'byte', 'short', 'null', 'this', 'super', 'synchronized'}


def _split_words(text):
    return re.findall(r'[A-Za-z_$][A-Za-z0-9_$]*', str(text or '').lower())


def _tfidf_scores(query_tokens, documents):
    query = Counter(query_tokens)
    if not query or not documents:
        return [0.0] * len(documents)
    document_count = len(documents)
    document_frequency = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    vocabulary = set(query)
    query_vector = {}
    for token, frequency in query.items():
        inverse = math.log((document_count + 1) / (document_frequency[token] + 1)) + 1
        query_vector[token] = frequency * inverse
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    scores = []
    for document in documents:
        vector = {}
        for token in vocabulary & set(document):
            inverse = math.log((document_count + 1) / (document_frequency[token] + 1)) + 1
            vector[token] = document[token] * inverse
        norm = math.sqrt(sum(value * value for value in vector.values()))
        dot = sum(query_vector[token] * vector.get(token, 0.0) for token in query_vector)
        scores.append(dot / (query_norm * norm) if query_norm and norm else 0.0)
    return scores


def tokens(text):
    return [token for token in _split_words(text) if token not in JAVA_WORDS]


def relative_path(value, instance):
    path = str(value or '').replace('\\', '/')
    marker = c.environment_name(instance) + '/'
    if marker in path: return path.split(marker, 1)[1]
    return path.lstrip('./')


def api_record(raw, instance):
    signature_key = next((k for k in raw if k.startswith('api_') and k.endswith('_signature')), None)
    if signature_key is None: raise ValueError('API record lacks a signature field')
    prefix = signature_key[:-len('_signature')]
    key = raw.get('api_key', '')
    owner = str(raw.get(prefix+'_belong_class', '') or '')
    module = str(raw.get(prefix+'_package', '') or '')
    if '#' in key:
        name = key.split('#', 1)[1].split('(', 1)[0]
    else:
        name = key.rsplit('::', 1)[-1].rsplit('.', 1)[-1].split('(', 1)[0]
    if name == '<init>': name = owner.rsplit('.', 1)[-1]
    return {'api_id': str(raw['api_id']), 'name': name, 'qualified_name': '.'.join(x for x in (module, owner, name) if x),
            'kind': prefix.removeprefix('api_'), 'signature': raw[signature_key],
            'docstring': raw.get(prefix+'_docstring', ''), 'source': raw.get(prefix+'_source_code', ''),
            'module': module, 'owner': owner, 'parents': raw.get(prefix+'_direct_parents', []),
            'file_path': relative_path(raw.get('file_path', ''), instance)}


def load_catalog(instance, target, library_dir, usage_dir, ast=None):
    key = instance['instance_id']
    library_path = Path(library_dir) / (key+'_source_code_apis.json')
    usage_path = Path(usage_dir) / (key+'.json')
    library = json.loads(library_path.read_text())
    if library.get('instance_id') != key or library.get('repo') != instance['repo']:
        raise ValueError('API library instance/repository mismatch')
    raw_apis = library.get('source_apis')
    if not isinstance(raw_apis, list): raise ValueError('source_apis must be a list')
    usages = json.loads(usage_path.read_text())
    if not isinstance(usages, list): raise ValueError('Internal usage index must be a list')
    apis, excluded = [], set()
    for raw in raw_apis:
        api = api_record(raw, instance)
        if api['file_path'] == target['file_path'] and api['name'] == target['name']:
            excluded.add(api['api_id'])
        else: apis.append(api)
    if ast is not None:
        same_file = [a for a in apis if a['file_path'] == target['file_path']]
        for api, parsed in zip(same_file, ast.parse_many([a['source'] for a in same_file])):
            if parsed['parse_error'] or any(m['name'] == target['name'] for m in parsed['methods']):
                excluded.add(api['api_id'])
        apis = [a for a in apis if a['api_id'] not in excluded]
    if len({a['api_id'] for a in apis}) != len(apis): raise ValueError('Duplicate API IDs')
    containing_callers = set()
    if ast is not None:
        same_file = [(i, row) for i, row in enumerate(usages) if relative_path(row.get('file_path'), instance) == target['file_path']]
        for (index, row), parsed in zip(same_file, ast.parse_many([str(row.get('source_code', '')) for _, row in same_file])):
            if parsed['parse_error'] or any(m['name'] == target['name'] for m in parsed['methods']): containing_callers.add(index)
    by_api, frequencies = defaultdict(list), Counter()
    for index, row in enumerate(usages):
        if index in containing_callers: continue
        caller_path = relative_path(row.get('file_path', ''), instance)
        if caller_path == target['file_path'] and target['name'] + '(' in str(row.get('function_signature', '')).replace(' ', ''):
            continue
        if '/test/' in caller_path or '/tests/' in caller_path: continue
        for record in row.get('source_code_apis', []):
            api_id = str(record.get('api_id', ''))
            if not api_id or api_id in excluded: continue
            by_api[api_id].append({'evidence_id': f'H2U{index+1}:{api_id}', 'caller_api_id': f'caller:{key}:{index+1}',
                                   'caller_signature': row.get('function_signature', ''), 'caller_file': caller_path,
                                   'line': row.get('start_line'),
                                   'caller_source': '\n'.join(str(row.get('source_code', '')).splitlines()[:60])})
            frequencies[api_id] += 1
    for api in apis: api['frequency'] = frequencies[api['api_id']]
    return apis, by_api, {'catalog_sha256': c.sha(library_path.read_bytes()),
                          'internal_usage_sha256': c.sha(usage_path.read_bytes()),
                          'target_records_excluded': len(excluded), 'catalog_api_count': len(apis),
                          'internal_usage_index_record_count': len(usages)}


def h1_evidence(code, target, apis, ast, top_k=20, full_source_top_k=5):
    if top_k < 1 or not 0 <= full_source_top_k <= top_k: raise ValueError('Invalid H1 limits')
    documents = [Counter(tokens('\n'.join(str(api.get(k, '')) for k in
                                          ('qualified_name', 'name', 'signature', 'docstring', 'source')))) for api in apis]
    query = tokens('\n'.join((target.get('signature', ''), target.get('docstring', ''), code)))
    scores = _tfidf_scores(query, documents)
    ranked = sorted(zip(scores, apis), key=lambda x: (-x[0], x[1]['api_id']))
    ranked = [(score, api) for score, api in ranked if score > 0][:top_k]
    facts = ast.parse_many([api['source'] for _, api in ranked])
    candidates = []
    for rank, ((score, api), parsed) in enumerate(zip(ranked, facts), 1):
        method = parsed['methods'][0] if parsed['methods'] else {'parameters': []}
        candidates.append({**api, 'evidence_id': f'H1A{rank}', 'rank': rank, 'tfidf_score': round(score, 8),
                           'include_source_in_diagnosis': rank <= full_source_top_k,
                           'parameters': [p['name'] for p in method['parameters']],
                           'required_parameters': [p['name'] for p in method['parameters'] if p['varargs'] != 'true'],
                           'called_apis': list(dict.fromkeys(x['name'] for x in parsed['calls'])),
                           'raises': parsed['raises'], 'return_shape': parsed['return_shape'],
                           'ast_parse_error': parsed['parse_error']})
    return {'strategy': 'tfidf_semantic_api_retrieval', 'query_fields': ['target_signature', 'target_docstring', 'generated_code'],
            'top_k': top_k, 'full_source_top_k': full_source_top_k, 'indexed_api_count': len(apis),
            'query_token_count': len(query), 'candidate_count': len(candidates), 'candidate_pool': candidates}


def h2_evidence(code, target, apis, usages, ast, max_calls=24, max_definitions=5, max_examples=3):
    parsed = ast.parse(code)
    by_name = defaultdict(list)
    for api in apis: by_name[api['name']].append(api)
    calls = []
    for index, call in enumerate(parsed['calls'][:max_calls], 1):
        receiver = call.get('receiver_type') or call.get('receiver', '')
        owner = receiver.split('<', 1)[0].rsplit('.', 1)[-1]
        if receiver in ('', 'this', 'super'): owner = target.get('class', '').rsplit('.', 1)[-1]
        candidates = sorted(by_name.get(call['name'], []),
                            key=lambda a: (a['owner'].rsplit('.', 1)[-1] != owner, a['module'] != target.get('module'), -a['frequency'], a['api_id']))[:max_definitions]
        definitions = [{**api, 'definition_evidence_id': 'definition:'+api['api_id'],
                        'source': '\n'.join(api['source'].splitlines()[:60]),
                        'usage_examples': usages.get(api['api_id'], [])[:max_examples],
                        'resolution': 'static_name_receiver_candidates_not_proven_binding'} for api in candidates]
        calls.append({'call_id': f'H2C{index}', 'evidence_id': f'generated:H2C{index}',
                      'line': call['line'], 'call_expression': call['expression'], 'callee': call['name'],
                      'receiver': call['receiver'], 'receiver_type': call['receiver_type'],
                      'positional_args': call['arguments'], 'keyword_args': [], 'api_definitions': definitions})
    return {'strategy': 'generated_calls_with_api_definitions_and_indexed_non_target_usage_examples',
            'parse_error': parsed['parse_error'], 'calls': calls, 'call_count': len(calls),
            'api_definition_count': sum(len(x['api_definitions']) for x in calls),
            'usage_example_count': sum(len(a['usage_examples']) for x in calls for a in x['api_definitions'])}


def build_evidence(instance, code, source_root, library_dir, usage_dir, ast, top_k=20, full_source_top_k=5):
    resolved, source, method, parsed = c.prepare_module(instance, source_root, ast)
    context, target = c.context_and_target(resolved, source, method, parsed)
    apis, usages, metadata = load_catalog(instance, target, library_dir, usage_dir, ast)
    return {'instance_id': instance['instance_id'], 'status': 'completed', 'original_code': code,
            'original_code_sha256': c.sha(code), 'input_origin': 'after_compile_feedback',
            'target': target, 'target_static_context': context, **metadata,
            'h1_evidence': h1_evidence(code, target, apis, ast, top_k, full_source_top_k),
            'h2_evidence': h2_evidence(code, target, apis, usages, ast),
            'tfidf_used': True, 'nicad_used': False, 'jscpd_used': False, 'test_invoked': False}
