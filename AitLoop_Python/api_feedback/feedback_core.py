"""Self-contained data, identity, catalog, retrieval, and static-evidence support."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import textwrap
import warnings
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from typing import Any, Dict, Mapping, Optional
from typing import Any, Dict, Mapping, Tuple
import builtins
from collections import Counter
import keyword
import math
from typing import Any, Dict, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence
from typing import Any, Dict, List, Mapping
import os
from typing import Any, Dict, List, Mapping, Sequence


# Source: catalog
API_KINDS = (('module_function', 'api_single_function_signature', 'api_single_function_docstring', 'api_single_function_source_code', 'api_single_function_package', ''), ('class_function', 'api_class_function_signature', 'api_class_function_docstring', 'api_class_function_source_code', 'api_class_function_package', 'api_class_function_belong_class'), ('class_variable', 'api_class_variable_signature', 'api_class_variable_docstring', 'api_class_variable_source_code', 'api_class_variable_package', 'api_class_variable_belong_class'))

class CatalogInputError(ValueError):
    """Raised when a saved API library cannot safely serve one instance."""

def terminal_name(value: str) -> str:
    return str(value or '').rsplit('.', 1)[-1]

def _catalog_target_name_from_signature(signature: str) -> str:
    match = re.search('(?:async\\s+)?def\\s+([A-Za-z_]\\w*(?:\\.[A-Za-z_]\\w*)*)', str(signature or ''))
    if match:
        return terminal_name(match.group(1))
    return terminal_name(str(signature or '').split('(', 1)[0].strip())

def _target_owner_from_signature(signature: str) -> str:
    match = re.search('(?:async\\s+)?def\\s+([A-Za-z_]\\w*(?:\\.[A-Za-z_]\\w*)*)', str(signature or ''))
    qualified = match.group(1) if match else str(signature or '').split('(', 1)[0].strip()
    parts = [part for part in qualified.split('.') if part and part != 'def']
    return parts[-2] if len(parts) >= 2 else ''

def normalize_relative_path(path: str, repo: str='', version: str='') -> str:
    value = str(path or '').replace('\\', '/')
    repo_key = str(repo or '').replace('/', '__')
    marker = f'{repo_key}__{version}/' if repo_key and version else ''
    if marker and marker in value:
        value = value.split(marker, 1)[1]
    for generic_marker in ('/evaluation/testbed_py_projects/', '/evaluation/testbed/'):
        if generic_marker not in value:
            continue
        tail = value.split(generic_marker, 1)[1]
        value = tail.split('/', 1)[1] if '/' in tail else tail
    return value.lstrip('./')

def dotted_name(node: ast.AST) -> str:
    parts: List[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    elif isinstance(current, ast.Call):
        nested = dotted_name(current.func)
        if nested:
            parts.append(nested)
    return '.'.join(reversed(parts))

def _call_names(node: ast.AST) -> Tuple[str, ...]:
    return tuple(sorted({dotted_name(item.func) for item in ast.walk(node) if isinstance(item, ast.Call) and dotted_name(item.func)}))

def _attribute_names(node: ast.AST) -> Tuple[str, ...]:
    return tuple(sorted({dotted_name(item) for item in ast.walk(node) if isinstance(item, ast.Attribute) and dotted_name(item)}))

def _parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    positional = list(node.args.posonlyargs) + list(node.args.args)
    all_arguments = positional + list(node.args.kwonlyargs)
    names = [item.arg for item in all_arguments if item.arg not in {'self', 'cls'}]
    required_count = max(0, len(positional) - len(node.args.defaults))
    required = [item.arg for item in positional[:required_count]]
    required.extend((item.arg for item, default in zip(node.args.kwonlyargs, node.args.kw_defaults) if default is None))
    required = [name for name in required if name not in {'self', 'cls'}]
    return (tuple(names), tuple(required))

def _decorators(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Tuple[str, ...]:
    result = []
    for decorator in node.decorator_list:
        try:
            result.append(ast.unparse(decorator))
        except Exception:
            result.append(type(decorator).__name__)
    return tuple(result)

def _signature_parameters(signature: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    value = str(signature or '').strip()
    head = value.split('(', 1)[0].strip()
    name = terminal_name(re.sub('^(?:async\\s+)?def\\s+', '', head))
    arguments = value[value.find('('):] if '(' in value else '()'
    candidate = f'def {name}{arguments}:\n    pass'
    try:
        node = ast.parse(candidate).body[0]
    except SyntaxError:
        return ((), ())
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ((), ())
    return _parameter_names(node)

def _record_descriptor(raw: Mapping[str, Any], include_source: bool=True) -> Optional[Dict[str, Any]]:
    for kind, signature_field, doc_field, source_field, package_field, owner_field in API_KINDS:
        signature = str(raw.get(signature_field, '') or '').strip()
        if not signature:
            continue
        head = re.sub('^(?:async\\s+)?def\\s+', '', signature).split('(', 1)[0].strip()
        return {'kind': kind, 'name': terminal_name(head), 'signature': signature, 'docstring': str(raw.get(doc_field, '') or ''), 'source_code': str(raw.get(source_field, '') or '') if include_source else '', 'module': str(raw.get(package_field, '') or ''), 'owner': str(raw.get(owner_field, '') or '') if owner_field else ''}
    return None

@dataclass(frozen=True)
class CatalogApi:
    api_id: str
    kind: str
    name: str
    signature: str
    module: str
    owner: str
    relative_path: str
    docstring: str
    source_code: str
    parameters: Tuple[str, ...]
    required_parameters: Tuple[str, ...]
    decorators: Tuple[str, ...]
    calls: Tuple[str, ...]
    attributes: Tuple[str, ...]
    direct_parents: Tuple[str, ...]
    indirect_parents: Tuple[str, ...]
    assignment_value: str

    @property
    def qualified_name(self) -> str:
        return '.'.join((part for part in (self.module, self.owner, self.name) if part))

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['qualified_name'] = self.qualified_name
        return result

@dataclass(frozen=True)
class SafeTargetIdentity:
    api_id: str
    kind: str
    name: str
    signature: str
    module: str
    owner: str
    relative_path: str
    parameters: Tuple[str, ...]
    required_parameters: Tuple[str, ...]
    direct_parents: Tuple[str, ...]
    decorators: Tuple[str, ...] = ()

@dataclass
class ExistingApiCatalog:
    source_path: str
    source_sha256: str
    instance_id: str
    repo: str
    version: str
    apis: List[CatalogApi] = field(default_factory=list)
    target_identities: List[SafeTargetIdentity] = field(default_factory=list)
    parse_errors: List[Dict[str, str]] = field(default_factory=list)
    raw_api_count: int = 0
    target_candidate_count: int = 0
    target_identity_resolution: Dict[str, Any] = field(default_factory=dict)

    @property
    def target_records_excluded(self) -> int:
        return len(self.target_identities)

def _parents(raw: Mapping[str, Any], suffix: str) -> Tuple[str, ...]:
    values = []
    for prefix in ('api_class_function', 'api_class_variable'):
        item = raw.get(f'{prefix}_{suffix}')
        if isinstance(item, list):
            values.extend((str(value) for value in item if value))
    return tuple(dict.fromkeys(values))

def _class_overview_owners(instance: Mapping[str, Any], target_name: str) -> Tuple[str, ...]:
    """Return owners whose safe class overview explicitly lists the target method."""
    owners: List[str] = []
    repo = str(instance.get('repo', '') or '')
    version = str(instance.get('version', '') or '')
    target_path = normalize_relative_path(str(instance.get('file_path', '') or ''), repo, version)
    target_module = target_path[:-3].replace('/', '.') if target_path.endswith('.py') else target_path.replace('/', '.')
    for item in instance.get('source_code_apis_singleAndClass', []) or []:
        if not isinstance(item, Mapping):
            continue
        signature = str(item.get('api_signature', '') or '')
        match = re.match('\\s*class\\s+([A-Za-z_]\\w*)\\s*\\{', signature)
        if not match:
            continue
        overview_path = normalize_relative_path(str(item.get('file_path', '') or ''), repo, version)
        overview_module = str(item.get('package_name', '') or '')
        if overview_path and overview_path != target_path:
            continue
        if not overview_path and overview_module and (overview_module != target_module):
            continue
        function_part = signature.split('function:', 1)[-1] if 'function:' in signature else ''
        if re.search(f'(?:^|[;\\s]){re.escape(target_name)}\\s*\\(', function_part):
            owners.append(match.group(1))
    return tuple(dict.fromkeys(owners))

def resolve_target_identity_from_catalog(api_library_path: str | Path, instance: Mapping[str, Any]) -> Dict[str, Any]:
    """Resolve target structure from source-free catalog descriptors only."""
    path = Path(api_library_path)
    raw = json.loads(path.read_text(encoding='utf-8'))
    repo = str(instance.get('repo', '') or '')
    version = str(instance.get('version', '') or '')
    target_path = normalize_relative_path(str(instance.get('file_path', '') or ''), repo, version)
    target_signature = str(instance.get('func_name', '') or '')
    target_name = _catalog_target_name_from_signature(target_signature)
    explicit_owner = _target_owner_from_signature(target_signature)
    base: Dict[str, Any] = {'status': 'missing', 'confidence': 'none', 'name': target_name, 'module': target_path[:-3].replace('/', '.') if target_path.endswith('.py') else target_path.replace('/', '.'), 'class': '', 'enclosing_classes': [], 'parents': [], 'decorators': [], 'kind': '', 'header_start_line': 0, 'definition_line': 0, 'end_line': 0, 'candidate_count': 0, 'source_file': str(path.resolve()), 'target_body_used': False}
    if not isinstance(raw, dict) or not isinstance(raw.get('source_apis'), list):
        base['reason'] = 'invalid saved API library'
        return base
    candidates: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = []
    for item in raw['source_apis']:
        if not isinstance(item, Mapping):
            continue
        descriptor = _record_descriptor(item, include_source=False)
        if descriptor is None:
            continue
        relative_path = normalize_relative_path(str(item.get('file_path', '') or ''), repo, version)
        if relative_path == target_path and descriptor['name'] == target_name:
            candidates.append((item, descriptor))
    base['candidate_count'] = len(candidates)
    selected = candidates
    confidence = 'none'
    overview_owners = _class_overview_owners(instance, target_name)
    owner_sources = [('qualified_signature', (explicit_owner,) if explicit_owner else ()), ('class_overview', overview_owners)]
    for owner_source, owner_hints in owner_sources:
        if len(owner_hints) != 1:
            continue
        owner_matches = [item for item in selected if str(item[1].get('owner', '') or '') in owner_hints]
        if len(owner_matches) == 1:
            selected = owner_matches
            confidence = owner_source
            break
        if not owner_matches:
            owner = owner_hints[0]
            signature_tail = target_signature.split('(', 1)[-1].lstrip()
            base.update({'status': 'resolved', 'confidence': f'{owner_source}_only', 'class': owner, 'enclosing_classes': [owner], 'kind': 'class_method' if signature_tail.startswith('cls') else 'instance_method', 'class_overview_owners': list(overview_owners), 'reason': f'target descriptor absent; owner resolved from {owner_source}', 'target_body_used': False})
            return base
    if len(selected) != 1:
        target_parameters, _ = _signature_parameters(target_signature)
        if target_parameters:
            signature_matches = [item for item in selected if _signature_parameters(str(item[1].get('signature', '') or ''))[0] == target_parameters]
            if len(signature_matches) == 1:
                selected = signature_matches
                confidence = 'catalog_signature'
    if len(selected) == 1 and confidence == 'none':
        confidence = 'catalog_unique'
    if len(selected) != 1:
        base.update({'status': 'ambiguous' if candidates else 'missing', 'reason': 'catalog candidates remain ambiguous' if candidates else 'target descriptor not found in catalog', 'class_overview_owners': list(overview_owners)})
        return base
    raw_item, descriptor = selected[0]
    owner = str(descriptor.get('owner', '') or '')
    signature = str(descriptor.get('signature', '') or '')
    if descriptor.get('kind') == 'module_function':
        kind = 'module_function'
    elif signature.split('(', 1)[-1].lstrip().startswith('cls'):
        kind = 'class_method'
    else:
        kind = 'instance_method'
    base.update({'status': 'resolved', 'confidence': confidence, 'module': str(descriptor.get('module', '') or base['module']), 'class': owner, 'enclosing_classes': [owner] if owner else [], 'parents': list(_parents(raw_item, 'direct_parents')), 'kind': kind, 'catalog_api_id': str(raw_item.get('api_id', '') or ''), 'target_body_used': False})
    return base

def _analyze_api(raw: Mapping[str, Any], descriptor: Mapping[str, Any], relative_path: str, parse_errors: List[Dict[str, str]]) -> CatalogApi:
    source = str(descriptor.get('source_code', '') or '')
    parameters, required = _signature_parameters(str(descriptor['signature']))
    decorators: Tuple[str, ...] = ()
    calls: Tuple[str, ...] = ()
    attributes: Tuple[str, ...] = ()
    assignment_value = ''
    if source:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', SyntaxWarning)
                tree = ast.parse(textwrap.dedent(source))
            function = next((item for item in tree.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
            if function is not None:
                parameters, required = _parameter_names(function)
                decorators = _decorators(function)
                calls = _call_names(function)
                attributes = _attribute_names(function)
            else:
                calls = _call_names(tree)
                attributes = _attribute_names(tree)
                assignment = next((item for item in tree.body if isinstance(item, (ast.Assign, ast.AnnAssign))), None)
                if assignment is not None:
                    value = assignment.value
                    try:
                        assignment_value = ast.unparse(value) if value is not None else ''
                    except Exception:
                        assignment_value = type(value).__name__ if value is not None else ''
        except SyntaxError as exc:
            parse_errors.append({'api_id': str(raw.get('api_id', '') or ''), 'path': relative_path, 'error': str(exc).splitlines()[0]})
    kind = str(descriptor['kind'])
    if kind == 'class_function':
        if 'classmethod' in decorators or str(descriptor['signature']).split('(', 1)[-1].lstrip().startswith('cls'):
            kind = 'class_method'
        elif 'staticmethod' in decorators:
            kind = 'static_method'
        else:
            kind = 'instance_method'
    return CatalogApi(api_id=str(raw.get('api_id', '') or ''), kind=kind, name=str(descriptor['name']), signature=str(descriptor['signature']), module=str(descriptor['module']), owner=str(descriptor['owner']), relative_path=relative_path, docstring=str(descriptor['docstring']), source_code=source, parameters=parameters, required_parameters=required, decorators=decorators, calls=calls, attributes=attributes, direct_parents=_parents(raw, 'direct_parents'), indirect_parents=_parents(raw, 'indirect_parents'), assignment_value=assignment_value)

def load_existing_api_catalog(api_library_path: str | Path, instance: Mapping[str, Any], target_identity: Optional[Mapping[str, Any]]=None) -> ExistingApiCatalog:
    """Load one saved API library, excluding target source before AST analysis."""
    path = Path(api_library_path)
    raw_bytes = path.read_bytes()
    raw = json.loads(raw_bytes.decode('utf-8'))
    if not isinstance(raw, dict) or not isinstance(raw.get('source_apis'), list):
        raise CatalogInputError(f'invalid saved API library: {path}')
    instance_id = str(instance.get('instance_id', '') or '')
    repo = str(instance.get('repo', '') or '')
    version = str(instance.get('version', '') or '')
    if str(raw.get('instance_id', '') or '') != instance_id:
        raise CatalogInputError('API library instance_id does not match target instance')
    if str(raw.get('repo', '') or '') != repo or str(raw.get('version', '') or '') != version:
        raise CatalogInputError('API library repo/version does not match target instance')
    target_path = normalize_relative_path(str(instance.get('file_path', '') or ''), repo, version)
    target_name = _catalog_target_name_from_signature(str(instance.get('func_name', '') or ''))
    catalog = ExistingApiCatalog(source_path=str(path.resolve()), source_sha256=hashlib.sha256(raw_bytes).hexdigest(), instance_id=instance_id, repo=repo, version=version, raw_api_count=len(raw['source_apis']), target_identity_resolution=dict(target_identity or {}))
    candidate_ids: List[str] = []
    candidate_descriptors: Dict[str, Dict[str, Any]] = {}
    for item in raw['source_apis']:
        if not isinstance(item, dict):
            continue
        descriptor = _record_descriptor(item, include_source=False)
        if descriptor is None:
            continue
        relative_path = normalize_relative_path(str(item.get('file_path', '') or ''), repo, version)
        if relative_path == target_path and descriptor['name'] == target_name:
            api_id = str(item.get('api_id', '') or '')
            candidate_ids.append(api_id)
            candidate_descriptors[api_id] = {**descriptor, 'relative_path': relative_path}
    catalog.target_candidate_count = len(candidate_ids)
    excluded_ids = set(candidate_ids)
    identity = target_identity if isinstance(target_identity, Mapping) else {}
    if identity.get('status') == 'resolved':
        expected_owner = str(identity.get('class', '') or '')
        expected_module = str(identity.get('module', '') or '')
        exact = [api_id for api_id in candidate_ids if str(candidate_descriptors[api_id].get('owner', '') or '') == expected_owner and (not expected_module or str(candidate_descriptors[api_id].get('module', '') or '') == expected_module)]
        if len(exact) == 1:
            excluded_ids = set(exact)
        elif not exact:
            excluded_ids = set()
    elif len(candidate_ids) == 1:
        excluded_ids = {candidate_ids[0]}
    for item in raw['source_apis']:
        if not isinstance(item, dict):
            continue
        descriptor = _record_descriptor(item, include_source=False)
        if descriptor is None:
            continue
        relative_path = normalize_relative_path(str(item.get('file_path', '') or ''), repo, version)
        api_id = str(item.get('api_id', '') or '')
        if api_id in excluded_ids:
            parameters, required = _signature_parameters(str(descriptor['signature']))
            identity_matches = identity.get('status') == 'resolved' and str(descriptor.get('owner', '') or '') == str(identity.get('class', '') or '')
            catalog.target_identities.append(SafeTargetIdentity(api_id=api_id, kind=str(identity.get('kind', '') or descriptor['kind']) if identity_matches else str(descriptor['kind']), name=str(descriptor['name']), signature=str(descriptor['signature']), module=str(descriptor['module']), owner=str(descriptor['owner']), relative_path=relative_path, parameters=parameters, required_parameters=required, direct_parents=tuple((str(value) for value in identity.get('parents', []) if value)) if identity_matches and identity.get('parents') else _parents(item, 'direct_parents'), decorators=tuple((str(value) for value in identity.get('decorators', []) if value)) if identity_matches else ()))
            continue
        descriptor = _record_descriptor(item, include_source=True)
        if descriptor is None:
            continue
        catalog.apis.append(_analyze_api(item, descriptor, relative_path, catalog.parse_errors))
    return catalog

def api_library_path(api_library_dir: str | Path, instance_id: str) -> Path:
    return Path(api_library_dir) / f'{instance_id}_source_code_apis.json'


# Source: facts
BUILTIN_NAMES = {'all', 'any', 'bool', 'bytes', 'dict', 'enumerate', 'filter', 'float', 'format', 'frozenset', 'getattr', 'hasattr', 'hash', 'int', 'isinstance', 'issubclass', 'iter', 'len', 'list', 'map', 'max', 'min', 'next', 'object', 'open', 'print', 'property', 'range', 'repr', 'reversed', 'round', 'set', 'setattr', 'slice', 'sorted', 'str', 'sum', 'super', 'tuple', 'type', 'zip'}

def api_summary(api: CatalogApi, max_source_lines: int=40) -> Dict[str, Any]:
    source_lines = api.source_code.splitlines()
    source = '\n'.join(source_lines[:max_source_lines])
    if len(source_lines) > max_source_lines:
        source += f'\n# ... {len(source_lines) - max_source_lines} more lines'
    return {'api_id': api.api_id, 'qualified_name': api.qualified_name, 'name': api.name, 'kind': api.kind, 'signature': api.signature, 'module': api.module, 'owner': api.owner, 'file_path': api.relative_path, 'docstring': api.docstring, 'source': source, 'direct_parents': list(api.direct_parents), 'calls': list(api.calls), 'attributes': list(api.attributes), 'parameter_protocols': _parameter_protocols(api.source_code)}

def _parameter_protocols(source: str) -> List[Dict[str, Any]]:
    if not source:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    function = next((node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if function is None:
        return []
    parameters = {item.arg for item in list(function.args.posonlyargs) + list(function.args.args) + list(function.args.kwonlyargs)}
    if function.args.vararg:
        parameters.add(function.args.vararg.arg)
    if function.args.kwarg:
        parameters.add(function.args.kwarg.arg)
    records: List[Dict[str, Any]] = []
    seen = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
            continue
        positions = []
        if isinstance(node.left, ast.Name) and node.left.id in parameters:
            positions.append((node.left.id, 'binary_subtraction_left_operand'))
        if isinstance(node.right, ast.Name) and node.right.id in parameters:
            positions.append((node.right.id, 'binary_subtraction_right_operand'))
        for parameter, kind in positions:
            record = {'parameter': parameter, 'kind': kind, 'expression': _facts_unparse(node), 'line': int(getattr(node, 'lineno', 0))}
            key = tuple(record.values())
            if key not in seen:
                seen.add(key)
                records.append(record)
    return records

def _with_relations(summary: Dict[str, Any], reasons: Sequence[str]) -> Dict[str, Any]:
    result = dict(summary)
    result['relation_reasons'] = list(dict.fromkeys((str(value) for value in reasons if value)))
    return result

def _facts_target_name_from_signature(signature: str) -> str:
    match = re.search('(?:async\\s+)?def\\s+([A-Za-z_]\\w*)', signature)
    return match.group(1) if match else terminal_name(signature.split('(', 1)[0].strip())

def target_facts(instance: Mapping[str, Any], catalog: Any, docstring: str='') -> Dict[str, Any]:
    identities = list(catalog.target_identities)
    identity = identities[0] if len(identities) == 1 else None
    resolution = dict(getattr(catalog, 'target_identity_resolution', {}) or {})
    resolved_structure = resolution if resolution.get('status') == 'resolved' else {}
    signature = str(instance.get('func_name', '') or '')
    name = identity.name if identity is not None else str(resolved_structure.get('name', '') or _facts_target_name_from_signature(signature))
    candidates = [{'api_id': candidate.api_id, 'name': candidate.name, 'signature': candidate.signature, 'module': candidate.module, 'class': candidate.owner, 'file_path': candidate.relative_path, 'parents': list(candidate.direct_parents)} for candidate in identities]
    return {'name': name, 'signature': signature, 'parameters': list(identity.parameters) if identity is not None else [], 'required_parameters': list(identity.required_parameters) if identity is not None else [], 'is_class_method': bool(identity.owner) if identity is not None else bool(resolved_structure.get('class')), 'file_path': str(instance.get('file_path', '') or ''), 'module': identity.module if identity is not None else str(resolved_structure.get('module', '') or ''), 'class': identity.owner if identity is not None else str(resolved_structure.get('class', '') or ''), 'parents': list(identity.direct_parents) if identity is not None else list(resolved_structure.get('parents', []) or []), 'decorators': list(identity.decorators) if identity is not None else list(resolved_structure.get('decorators', []) or []), 'kind': identity.kind if identity is not None else str(resolved_structure.get('kind', '') or ''), 'identity_candidate_count': len(identities), 'identity_ambiguous': len(identities) > 1, 'identity_candidates': candidates, 'identity_resolution': resolution, 'catalog_candidate_count': int(getattr(catalog, 'target_candidate_count', len(identities))), 'docstring': docstring, 'repo': str(instance.get('repo', '') or ''), 'version': str(instance.get('version', '') or '')}

def same_file_apis(catalog: Any, target_path: str, limit: int, max_source_lines: int=40) -> List[Dict[str, Any]]:
    return [api_summary(api, max_source_lines) for api in catalog.apis if api.relative_path == target_path][:limit]

def same_class_apis(catalog: Any, target_owner: str, limit: int, max_source_lines: int=40) -> List[Dict[str, Any]]:
    if not target_owner:
        return []
    return [api_summary(api, max_source_lines) for api in catalog.apis if api.owner == target_owner][:limit]

def _generated_focus_names(generated_facts: Mapping[str, Any]) -> Set[str]:
    names: Set[str] = set()
    for item in generated_facts.get('api_calls', []):
        if isinstance(item, dict):
            value = terminal_name(str(item.get('call_name', '') or ''))
            if value:
                names.add(value)
    for item in generated_facts.get('attribute_accesses', []):
        if isinstance(item, dict):
            value = str(item.get('attribute', '') or '')
            if value:
                names.add(terminal_name(value))
    return names

def relationship_ranked_same_file_apis(catalog: Any, target: Mapping[str, Any], generated_facts: Mapping[str, Any], recommended_api_names: Sequence[str], limit: int, max_source_lines: int=40) -> List[Dict[str, Any]]:
    """Rank already-saved same-file APIs by structural relation, never retrieval."""
    target_path = str(target.get('file_path', '') or '')
    target_owner = str(target.get('class', '') or '')
    parent_owners = {str(value) for value in target.get('parents', []) if value}
    target_name = str(target.get('name', '') or '')
    generated_names = _generated_focus_names(generated_facts)
    recommended_names = {terminal_name(str(value or '')) for value in recommended_api_names if value}
    ranked = []
    for source_order, api in enumerate(catalog.apis):
        if api.relative_path != target_path:
            continue
        reasons: List[str] = []
        priorities: List[int] = []
        if target_owner and api.owner == target_owner:
            reasons.append('same_owner')
            priorities.append(0)
        if api.owner and api.owner in parent_owners:
            reasons.append('parent_owner')
            priorities.append(1)
        if api.name in generated_names:
            reasons.append('generated_symbol')
            priorities.append(2)
        if api.name in recommended_names:
            reasons.append('recommended_symbol')
            priorities.append(3)
        if target_name and any((terminal_name(call) == target_name for call in api.calls)):
            reasons.append('target_caller')
            priorities.append(4)
        priority = min(priorities) if priorities else 9
        ranked.append((priority, -len(reasons), source_order, api, reasons or ['same_file']))
    ranked.sort(key=lambda item: item[:3])
    return [_with_relations(api_summary(api, max_source_lines), reasons) for _, _, _, api, reasons in ranked[:max(0, limit)]]

def parent_apis(catalog: Any, instance: Mapping[str, Any], max_source_lines: int=40) -> List[Dict[str, Any]]:
    identities = catalog.target_identities
    if len(identities) != 1:
        return []
    parents = list(identities[0].direct_parents)
    result: List[Dict[str, Any]] = []
    for parent in parents:
        result.append({'parent': parent, 'kind': 'parent_class'})
        for api in catalog.apis:
            if api.owner == parent:
                reasons = ['parent_owner']
                if api.name == _facts_target_name_from_signature(str(instance.get('func_name', '') or '')):
                    reasons.append('parent_same_name')
                result.append(_with_relations(api_summary(api, max_source_lines), reasons))
    return result

def resolve_generated_apis(generated_facts: Mapping[str, Any], catalog: Any, max_source_lines: int=40) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    resolved: List[Dict[str, Any]] = []
    unresolved: List[Dict[str, Any]] = []
    for call in generated_facts.get('api_calls', []):
        name = str(call.get('call_name', ''))
        terminal = terminal_name(name)
        matches = [api_summary(api, max_source_lines) for api in catalog.apis if api.name == terminal]
        if matches:
            resolved.append({'call': name, 'call_id': call.get('call_id'), 'resolved': True, 'matches': matches[:5]})
        elif terminal in BUILTIN_NAMES or name in {'super', 'self'}:
            continue
        else:
            unresolved.append({'call': name, 'call_id': call.get('call_id'), 'resolved': False, 'reason': 'no exact-version project symbol match'})
    return (resolved, unresolved)

def non_target_usage_examples(catalog: Any, focus_api_names: Sequence[str], per_api: int, total: int) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    seen_focus = set()
    for focus_name in focus_api_names:
        if not focus_name or focus_name in seen_focus:
            continue
        seen_focus.add(focus_name)
        for api in catalog.apis:
            if not api.calls or focus_name not in api.calls:
                continue
            call_sites = _call_sites_from_source(api, focus_name, max_sites=per_api)
            examples.append({'api': focus_name, 'caller': api.qualified_name, 'caller_file': api.relative_path, 'call_sites': call_sites})
            if len(examples) >= total:
                return examples
    return examples

def target_callers(catalog: Any, target_name: str, limit: int, max_source_lines: int=40, target_owner: str='', target_module: str='', target_parents: Sequence[str]=(), target_signature: str='') -> List[Dict[str, Any]]:
    """Return bounded saved-source callers without claiming exact type binding."""
    if not target_name:
        return []
    ranked: List[Tuple[int, int, Dict[str, Any]]] = []
    parent_names = {str(value) for value in target_parents if value}
    for source_order, api in enumerate(catalog.apis):
        if not any((terminal_name(call) == target_name for call in api.calls)):
            continue
        sites = _call_sites_from_source(api, target_name, max_sites=3)
        for site in sites:
            call = str(site.get('call', '') or '')
            confidence = 'supporting_only'
            priority = 9
            if target_owner and api.owner == target_owner and (call in {f'self.{target_name}', f'cls.{target_name}'}):
                confidence = 'exact_same_owner'
                priority = 0
            elif target_owner and call == f'{target_owner}.{target_name}':
                confidence = 'exact_owner_qualified'
                priority = 1
            elif target_owner and target_owner in set(api.direct_parents) | set(api.indirect_parents):
                if call in {f'self.{target_name}', f'cls.{target_name}'}:
                    confidence = 'exact_subclass_receiver'
                    priority = 2
            elif api.owner in parent_names and call.startswith('super'):
                confidence = 'parent_protocol'
                priority = 3
            elif not target_owner and (not api.owner) and (api.module == target_module) and (call == target_name):
                confidence = 'exact_module_binding'
                priority = 1
            record = {'evidence_id': f"caller:{api.qualified_name}:{site.get('line', 0)}", 'match_basis': 'owner_and_receiver_in_saved_source' if confidence != 'supporting_only' else 'terminal_name_in_saved_source', 'binding_confidence': confidence, 'caller': api_summary(api, max_source_lines), 'call': call, 'args': site.get('args', []), 'kwargs': site.get('kwargs', []), 'result_consumption': site.get('result_consumption', ''), 'line': site.get('line', 0), 'source_excerpt': site.get('source_excerpt', ''), 'argument_binding': bind_target_call_arguments(target_signature, site.get('args', []), site.get('kwargs', []))}
            ranked.append((priority, source_order, record))
    ranked.sort(key=lambda item: item[:2])
    return [item[2] for item in ranked[:max(0, limit)]]

def bind_target_call_arguments(signature: str, args: Sequence[str], kwargs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Bind saved call-site expressions to fixed and variadic target parameters."""
    value = str(signature or '').strip()
    value = re.sub('((?:async\\s+)?def\\s+)(?:[A-Za-z_]\\w*\\.)+', '\\1', value, count=1)
    if value and (not value.endswith(':')):
        value += ':'
    try:
        tree = ast.parse(value + '\n    pass')
        function = next((node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))))
    except (SyntaxError, StopIteration):
        return {'status': 'signature_parse_error', 'raw_args': list(args), 'raw_kwargs': [dict(item) for item in kwargs]}
    positional_names = [item.arg for item in list(function.args.posonlyargs) + list(function.args.args)]
    if positional_names and positional_names[0] in {'self', 'cls'}:
        positional_names = positional_names[1:]
    fixed_count = min(len(positional_names), len(args))
    fixed = {positional_names[index]: str(args[index]) for index in range(fixed_count)}
    remaining = [str(item) for item in args[fixed_count:]]
    vararg = function.args.vararg.arg if function.args.vararg else ''
    return {'status': 'bound', 'fixed_positional': fixed, 'variadic_parameter': vararg, 'variadic_arguments': remaining if vararg else [], 'variadic_argument_count': len(remaining) if vararg else 0, 'extra_positional_without_vararg': remaining if not vararg else [], 'keyword_arguments': [dict(item) for item in kwargs]}

def target_state_contracts(catalog: Any, target: Mapping[str, Any], generated_facts: Mapping[str, Any], limit: int, max_source_lines: int=40) -> List[Dict[str, Any]]:
    owner = str(target.get('class', '') or '')
    if not owner or target.get('identity_ambiguous'):
        return []
    generated_attributes: Set[str] = {str(item.get('attribute', '') or '') for item in generated_facts.get('attribute_accesses', []) if isinstance(item, dict) and item.get('attribute')}
    for item in generated_facts.get('state_mutations', []):
        if not isinstance(item, dict):
            continue
        expression = str(item.get('target', '') or item.get('receiver', '') or '')
        parts = expression.split('.')
        if len(parts) >= 2 and parts[0] in {'self', 'cls'}:
            generated_attributes.add(parts[1].split('[', 1)[0])
    owner_apis = [api for api in catalog.apis if api.owner == owner]
    owner_api_names = {api.name for api in owner_apis}
    constructor_attributes: Set[str] = set()
    owner_attribute_frequency: Dict[str, int] = {}
    for api in owner_apis:
        for expression in api.attributes:
            parts = expression.split('.')
            if len(parts) < 2 or parts[0] not in {'self', 'cls'}:
                continue
            attribute = parts[1].split('[', 1)[0]
            if not attribute or attribute in owner_api_names:
                continue
            owner_attribute_frequency[attribute] = owner_attribute_frequency.get(attribute, 0) + 1
            if api.name == '__init__':
                observations = _attribute_observations(api.source_code, attribute)
                if any((item.get('access') == 'write' for item in observations)):
                    constructor_attributes.add(attribute)
    focus_attributes = sorted(set(generated_attributes) | constructor_attributes | set(owner_attribute_frequency), key=lambda value: (0 if value in generated_attributes else 1 if value in constructor_attributes else 2, -owner_attribute_frequency.get(value, 0), value))
    if not focus_attributes:
        return []
    result: List[Dict[str, Any]] = []
    for attribute in focus_attributes:
        for api in owner_apis:
            observations = _attribute_observations(api.source_code, attribute)
            if not observations:
                continue
            result.append({'evidence_id': f'state:{attribute}:{api.qualified_name}', 'attribute': attribute, 'match_basis': 'same_owner_saved_source_attribute_access', 'relation_reasons': ['generated_attribute' if attribute in generated_attributes else 'owner_state_inventory'], 'api': api_summary(api, max_source_lines), 'observations': observations})
            if len(result) >= limit:
                return result
    return result

def import_bindings(catalog: Any, focus_names: Sequence[str], limit: int) -> List[Dict[str, Any]]:
    """Publish only direct definitions; saved catalog data cannot verify re-exports."""
    focus_terminals = [terminal_name(name) for name in focus_names if name]
    ordered: List[CatalogApi] = []
    seen: Set[str] = set()
    for name in focus_terminals:
        for api in catalog.apis:
            identity = api.api_id or f'{api.qualified_name}:{api.kind}'
            if api.name == name and identity not in seen:
                seen.add(identity)
                ordered.append(api)
    result: List[Dict[str, Any]] = []
    for api in ordered[:limit]:
        is_module_symbol = not api.owner
        direct_import = f'from {api.module} import {api.name}' if is_module_symbol and api.module and api.name else ''
        receiver_form = api.name if is_module_symbol else f'{api.owner}.{api.name}'
        result.append({'evidence_id': f'binding:{api.qualified_name}', 'api_id': api.api_id, 'qualified_name': api.qualified_name, 'name': api.name, 'kind': api.kind, 'module': api.module, 'owner': api.owner, 'file_path': api.relative_path, 'direct_import': direct_import, 'receiver_form': receiver_form, 'reexport_verified': False})
    return result

def external_symbol_bindings(generated_facts: Mapping[str, Any], target: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Resolve generated external names against a complete target-module inventory."""
    resolution = dict(target.get('identity_resolution', {}) or {})
    complete = bool(resolution.get('module_binding_inventory_complete'))
    inventory = [item for item in resolution.get('module_bindings', []) if isinstance(item, dict) and item.get('name')]
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for item in inventory:
        by_name.setdefault(str(item['name']), []).append(dict(item))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for load in generated_facts.get('external_name_loads', []):
        if isinstance(load, dict) and load.get('name'):
            grouped.setdefault(str(load['name']), []).append(dict(load))
    result = []
    for name in sorted(grouped):
        matches = by_name.get(name, [])
        status = 'present' if matches else 'absent' if complete else 'unknown'
        result.append({'evidence_id': f'external_binding:{name}', 'name': name, 'target_module': str(target.get('module', '') or ''), 'exact_target_module_binding': status, 'inventory_complete': complete, 'generated_loads': grouped[name], 'matching_bindings': matches})
    return result

def _facts_set_parents(node: ast.AST) -> None:
    for child in ast.iter_child_nodes(node):
        child._parent = node
        _facts_set_parents(child)

def _call_sites_from_source(api: CatalogApi, called: str, max_sites: int) -> List[Dict[str, Any]]:
    """Parse one caller's source and return structured call-site facts."""
    if not api.source_code:
        return []
    try:
        tree = ast.parse(api.source_code)
    except SyntaxError:
        return []
    _facts_set_parents(tree)
    result: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        if terminal_name(name) != called:
            continue
        result_consumption = _call_result_consumption(tree, node)
        result.append({'call': name, 'args': [_facts_unparse(arg) for arg in node.args], 'kwargs': [{'name': kw.arg, 'value': _facts_unparse(kw.value)} for kw in node.keywords], 'return_handling': result_consumption, 'result_consumption': result_consumption, 'line': node.lineno, 'source_excerpt': _facts_source_excerpt(api.source_code, node.lineno)})
        if len(result) >= max_sites:
            break
    return result

def _call_result_consumption(tree: ast.AST, call: ast.Call) -> str:
    parent = getattr(call, '_parent', None)
    if isinstance(parent, ast.Return):
        return 'returned directly'
    if isinstance(parent, ast.Attribute):
        return 'chained attribute access: ' + _facts_unparse(parent)
    if isinstance(parent, ast.Subscript):
        return 'indexed directly: ' + _facts_unparse(parent)
    if isinstance(parent, ast.Call):
        return 'passed directly into call: ' + _facts_unparse(parent)
    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
        targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
        names = [_facts_unparse(target) for target in targets]
        details = ['reassigned to ' + ', '.join(names)]
        simple_names = {target.id for target in targets if isinstance(target, ast.Name)}
        later_uses: List[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name) or node.id not in simple_names:
                continue
            if not isinstance(node.ctx, ast.Load) or node.lineno <= call.lineno:
                continue
            use_parent = getattr(node, '_parent', None)
            expression = _facts_unparse(use_parent) if use_parent is not None else node.id
            if expression not in later_uses:
                later_uses.append(expression)
        if later_uses:
            details.append('later consumed as ' + ', '.join(later_uses[:5]))
        return '; '.join(details)
    if isinstance(parent, (ast.If, ast.Compare, ast.BoolOp)):
        return 'used in control flow: ' + _facts_unparse(parent)
    return 'result consumption not visible in saved function'

def _facts_source_excerpt(source: str, line: int, radius: int=2) -> str:
    lines = source.splitlines()
    start = max(0, line - radius - 1)
    end = min(len(lines), line + radius)
    return '\n'.join(lines[start:end])

def _attribute_observations(source: str, attribute: str) -> List[Dict[str, Any]]:
    if not source:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    _facts_set_parents(tree)
    result: List[Dict[str, Any]] = []
    seen = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        expression = _dotted(node)
        if expression not in {f'self.{attribute}', f'cls.{attribute}'}:
            continue
        access = 'write' if isinstance(node.ctx, ast.Store) else 'read'
        parent = getattr(node, '_parent', None)
        value = ''
        if isinstance(parent, ast.Assign):
            value = _facts_unparse(parent.value)
        record = {'access': access, 'expression': expression, 'value': value, 'line': node.lineno}
        key = tuple(record.values())
        if key not in seen:
            seen.add(key)
            result.append(record)
    return result

def _dotted(node: ast.AST) -> str:
    parts: List[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    return '.'.join(reversed(parts))

def _facts_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__

def build_project_facts(instance: Mapping[str, Any], generated_facts: Mapping[str, Any], catalog: Any, limits: Mapping[str, Any], recommended_api_names: Sequence[str]=()) -> Dict[str, Any]:
    target = target_facts(instance, catalog)
    max_source_lines = int(limits.get('max_source_lines', 40))
    resolved, unresolved = resolve_generated_apis(generated_facts, catalog, max_source_lines)
    full_same_file = same_file_apis(catalog, target['file_path'], 100000, max_source_lines)
    full_same_class = same_class_apis(catalog, target['class'], 100000, max_source_lines)
    focus_names = [item['name'] for item in full_same_file]
    focus_names += [item['name'] for item in full_same_class]
    focus_names += [item['call'] for item in resolved]
    focus_names += list(recommended_api_names)
    caller_facts = target_callers(catalog, str(target.get('name', '') or ''), limit=int(limits.get('max_target_callers', 12)), max_source_lines=max_source_lines, target_owner=str(target.get('class', '') or ''), target_module=str(target.get('module', '') or ''), target_parents=target.get('parents', []), target_signature=str(target.get('signature', '') or ''))
    state_facts = target_state_contracts(catalog, target, generated_facts, limit=int(limits.get('max_state_contracts', 20)), max_source_lines=max_source_lines)
    return {'target': target, 'resolved_generated_apis': resolved, 'unresolved_generated_calls': unresolved, 'all_same_file_names': [item['name'] for item in full_same_file], 'all_same_class_names': [item['name'] for item in full_same_class], 'same_file_symbol_usage': {item['name']: {'calls': item.get('calls', []), 'attributes': item.get('attributes', [])} for item in full_same_file}, 'same_class_symbol_usage': {item['name']: {'calls': item.get('calls', []), 'attributes': item.get('attributes', [])} for item in full_same_class}, 'same_file_apis': relationship_ranked_same_file_apis(catalog, target, generated_facts, recommended_api_names, limit=int(limits.get('max_same_file_apis', 30)), max_source_lines=max_source_lines), 'same_class_apis': full_same_class[:int(limits.get('max_same_class_apis', 20))], 'parent_apis': parent_apis(catalog, instance, max_source_lines)[:int(limits.get('max_parent_apis', 10))], 'non_target_usage_examples': non_target_usage_examples(catalog, focus_names, per_api=int(limits.get('max_usage_examples_per_api', 3)), total=int(limits.get('max_usage_examples_total', 20))), 'target_callers': caller_facts, 'target_state_contracts': state_facts, 'import_bindings': import_bindings(catalog, focus_names, limit=int(limits.get('max_import_bindings', 50))), 'external_symbol_bindings': external_symbol_bindings(generated_facts, target)}


# Source: target_identity
def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0

def _target_name(signature: str) -> str:
    match = re.search('(?:async\\s+)?def\\s+([A-Za-z_]\\w*(?:\\.[A-Za-z_]\\w*)*)', str(signature or ''))
    if match:
        return match.group(1).rsplit('.', 1)[-1]
    return str(signature or '').split('(', 1)[0].strip().rsplit('.', 1)[-1]

def _module_from_path(file_path: str) -> str:
    value = str(file_path or '').replace('\\', '/').lstrip('./')
    if value.endswith('.py'):
        value = value[:-3]
    if value.endswith('/__init__'):
        value = value[:-len('/__init__')]
    return value.replace('/', '.')

def _identity_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__

def _identity_set_parents(tree: ast.AST) -> None:
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            setattr(child, '_target_identity_parent', parent)

def _candidate_header_start(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    decorator_lines = [getattr(item, 'lineno', node.lineno) for item in node.decorator_list]
    return min([node.lineno, *decorator_lines])

def _candidate_record(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Dict[str, Any]:
    classes = []
    parent: Optional[ast.AST] = getattr(node, '_target_identity_parent', None)
    while parent is not None:
        if isinstance(parent, ast.ClassDef):
            classes.append(parent)
        parent = getattr(parent, '_target_identity_parent', None)
    owner = classes[0].name if classes else ''
    parents = [_identity_unparse(item) for item in classes[0].bases] if classes else []
    decorators = [_identity_unparse(item) for item in node.decorator_list]
    decorator_terminals = {item.rsplit('.', 1)[-1] for item in decorators}
    if not owner:
        kind = 'module_function'
    elif 'classmethod' in decorator_terminals:
        kind = 'class_method'
    elif 'staticmethod' in decorator_terminals:
        kind = 'static_method'
    else:
        kind = 'instance_method'
    return {'node': node, 'name': node.name, 'class': owner, 'enclosing_classes': [item.name for item in classes], 'parents': parents, 'decorators': decorators, 'kind': kind, 'header_start_line': _candidate_header_start(node), 'definition_line': node.lineno, 'end_line': getattr(node, 'end_lineno', node.lineno)}

def _binding_target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        result = []
        for item in node.elts:
            result.extend(_binding_target_names(item))
        return result
    return []

def _module_statements(statements, conditional: bool=False):
    """Yield module-scope statements without traversing function/class bodies."""
    for statement in statements:
        yield (statement, conditional)
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nested_groups = []
        for field in ('body', 'orelse', 'finalbody'):
            value = getattr(statement, field, None)
            if isinstance(value, list):
                nested_groups.append(value)
        if isinstance(statement, ast.Try):
            nested_groups.extend((handler.body for handler in statement.handlers))
        match_cases = getattr(statement, 'cases', [])
        nested_groups.extend((case.body for case in match_cases))
        for group in nested_groups:
            yield from _module_statements(group, conditional=True)

def _module_bindings(tree: ast.Module) -> list[Dict[str, Any]]:
    records = []
    seen = set()

    def add(name: str, kind: str, line: int, conditional: bool, **extra: Any) -> None:
        key = (name, kind, line)
        if not name or key in seen:
            return
        seen.add(key)
        records.append({'name': name, 'kind': kind, 'line': line, 'conditional': conditional, **extra})
    for node, conditional in _module_statements(tree.body):
        line = int(getattr(node, 'lineno', 0))
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.asname or alias.name.split('.', 1)[0], 'import', line, conditional, module=alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                add(alias.asname or alias.name, 'from_import', line, conditional, module=node.module or '', imported_name=alias.name, level=node.level)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.name, 'function', line, conditional)
        elif isinstance(node, ast.ClassDef):
            add(node.name, 'class', line, conditional)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in _binding_target_names(target):
                    add(name, 'assignment', line, conditional)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            for name in _binding_target_names(node.target):
                add(name, 'assignment', line, conditional)
    return sorted(records, key=lambda item: (item['line'], item['name']))

def resolve_target_identity(instance: Mapping[str, Any], source_root: str | Path) -> Dict[str, Any]:
    """Return structural target metadata; never return target source or body facts."""
    name = _target_name(str(instance.get('func_name', '') or ''))
    repo_key = str(instance.get('repo', '') or '').replace('/', '__')
    version = str(instance.get('version', '') or '')
    file_path = str(instance.get('file_path', '') or '').replace('\\', '/').lstrip('./')
    source_path = Path(source_root) / f'{repo_key}__{version}' / file_path
    base: Dict[str, Any] = {'status': 'missing', 'confidence': 'none', 'name': name, 'module': _module_from_path(file_path), 'class': '', 'enclosing_classes': [], 'parents': [], 'decorators': [], 'kind': '', 'header_start_line': 0, 'definition_line': 0, 'end_line': 0, 'candidate_count': 0, 'source_file': str(source_path), 'target_body_used': False, 'module_binding_inventory_complete': False, 'module_bindings': []}
    if not name or not source_path.is_file():
        base['reason'] = 'target source file not found' if name else 'target name missing'
        return base
    try:
        tree = ast.parse(source_path.read_text(encoding='utf-8', errors='replace'))
    except SyntaxError as exc:
        base.update({'status': 'parse_error', 'reason': str(exc).splitlines()[0]})
        return base
    _identity_set_parents(tree)
    base['module_binding_inventory_complete'] = True
    base['module_bindings'] = _module_bindings(tree)
    candidates = [_candidate_record(node) for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    base['candidate_count'] = len(candidates)
    start_line = _safe_int(instance.get('start_line'))
    end_line = _safe_int(instance.get('end_line')) or start_line
    selected = []
    confidence = 'none'
    if start_line:
        selected = [item for item in candidates if item['header_start_line'] <= end_line and start_line <= item['end_line']]
        if len(selected) == 1:
            confidence = 'exact_line'
    if not selected and len(candidates) == 1:
        selected = candidates
        confidence = 'unique_name'
    if len(selected) != 1:
        base.update({'status': 'ambiguous' if candidates else 'missing', 'reason': 'multiple same-name functions and no unique line overlap' if candidates else 'target function not found in source'})
        return base
    chosen = {key: value for key, value in selected[0].items() if key != 'node'}
    base.update(chosen)
    base.update({'status': 'resolved', 'confidence': confidence, 'target_body_used': False})
    return base


# Source: safe_identity
def _generated_relations(code: str) -> Tuple[set[str], set[str]]:
    attributes: set[str] = set()
    methods: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return (attributes, methods)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if isinstance(node.value, ast.Name) and node.value.id in {'self', 'cls'}:
            attributes.add(node.attr)
            if isinstance(getattr(node, 'ctx', None), ast.Load):
                methods.add(node.attr)
    return (attributes, methods)

def resolve_relation_aware_target(instance: Mapping[str, Any], generated_code: str, catalog: Any, structural: Mapping[str, Any] | None=None) -> Dict[str, Any]:
    """Choose an owner from safe descriptors and non-target sibling relations."""
    structural = dict(structural or {})
    candidates = list(getattr(catalog, 'target_identities', []) or [])
    generated_attributes, generated_methods = _generated_relations(generated_code)
    structural_owner = str(structural.get('class', '') or '')
    scores = []
    for candidate in candidates:
        owner = str(candidate.owner or '')
        siblings = [api for api in catalog.apis if owner and api.owner == owner]
        sibling_names = {api.name for api in siblings}
        sibling_attributes = {value.split('.', 1)[1].split('[', 1)[0] for api in siblings for value in api.attributes if value.startswith(('self.', 'cls.')) and '.' in value}
        attribute_overlap = sorted(generated_attributes & sibling_attributes)
        method_overlap = sorted(generated_methods & sibling_names)
        score = 3.0 * len(attribute_overlap) + 2.0 * len(method_overlap)
        evidence = [f'generated_attribute:{value}' for value in attribute_overlap]
        evidence += [f'generated_method:{value}' for value in method_overlap]
        if structural_owner and owner == structural_owner:
            score += 1.0
            evidence.append('structural_owner_hint')
        if candidate.module and candidate.module == structural.get('module'):
            score += 0.5
            evidence.append('structural_module_hint')
        scores.append({'api_id': candidate.api_id, 'class': owner, 'module': candidate.module, 'signature': candidate.signature, 'kind': candidate.kind, 'parents': list(candidate.direct_parents), 'score': score, 'identity_evidence': evidence})
    scores.sort(key=lambda item: (-float(item['score']), str(item['class']), str(item['api_id'])))
    selected: Dict[str, Any] = {}
    if len(scores) == 1:
        selected = scores[0]
    elif scores and float(scores[0]['score']) > 0 and (len(scores) == 1 or float(scores[0]['score']) > float(scores[1]['score'])):
        selected = scores[0]
    result: Dict[str, Any] = {'status': 'resolved' if selected else 'ambiguous' if scores else 'missing', 'confidence': 'relation_unique' if selected and len(scores) > 1 else 'catalog_unique' if selected else 'none', 'name': str(getattr(candidates[0], 'name', '') if candidates else structural.get('name', '') or ''), 'module': str(selected.get('module', '') or structural.get('module', '') or ''), 'class': str(selected.get('class', '') or ''), 'parents': list(selected.get('parents', []) or []), 'kind': str(selected.get('kind', '') or structural.get('kind', '') or ''), 'identity_evidence': list(selected.get('identity_evidence', []) or []), 'candidate_scores': scores, 'candidate_count': len(scores), 'target_body_used': False, 'all_same_path_name_sources_excluded': True, 'module_binding_inventory_complete': bool(structural.get('module_binding_inventory_complete')), 'module_bindings': [dict(item) for item in structural.get('module_bindings', []) or [] if isinstance(item, Mapping)]}
    return result

def load_safe_catalog_and_target(args: Any, instance: Mapping[str, Any], generated_code: str, docstring: str) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Load the catalog with every same-path/same-name target candidate excluded."""
    instance_id = str(instance.get('instance_id', '') or '')
    path = api_library_path(args.api_library_dir, instance_id)
    if not Path(path).is_file():
        raise FileNotFoundError(f'saved API library not found: {path}')
    structural: Dict[str, Any] = {}
    if getattr(args, 'target_source_root', ''):
        structural = resolve_target_identity(instance, args.target_source_root)
    catalog = load_existing_api_catalog(path, instance, None)
    identity = resolve_relation_aware_target(instance, generated_code, catalog, structural)
    catalog.target_identity_resolution = identity
    target = target_facts(instance, catalog, docstring)
    target['class'] = identity.get('class', '')
    target['module'] = identity.get('module', target.get('module', ''))
    target['parents'] = identity.get('parents', [])
    target['kind'] = identity.get('kind', target.get('kind', ''))
    target['identity_resolution'] = identity
    target['module_binding_inventory_complete'] = identity.get('module_binding_inventory_complete', False)
    target['module_bindings'] = identity.get('module_bindings', [])
    target['target_body_used'] = False
    target['target_records_excluded'] = int(getattr(catalog, 'target_records_excluded', 0))
    return (catalog, target, identity)


# Source: analysis
BUILTIN_CALLS = set(dir(builtins)) | {'super', 'classmethod', 'staticmethod', 'property'}

BINDING_PRIORITY = {'exact_import': 0, 'exact_same_owner': 0, 'exact_parent_owner': 0, 'exact_owner_qualified': 0, 'strong_same_module': 1, 'supporting_terminal_only': 2}

def _analysis_set_parents(tree: ast.AST) -> None:
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            child._h2_parent = parent

def _analysis_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ''
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__

def _analysis_callee(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = _analysis_callee(node.value)
        return f'{left}.{node.attr}' if left else node.attr
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'super'):
        return 'super()'
    return _analysis_unparse(node)

def _analysis_source_excerpt(source: str, line: int, radius: int=2) -> str:
    lines = source.splitlines()
    return '\n'.join(lines[max(0, line - radius - 1):min(len(lines), line + radius)])

def _result_handling(call: ast.Call) -> str:
    parent = getattr(call, '_h2_parent', None)
    if isinstance(parent, ast.Return):
        return 'returned_directly'
    if isinstance(parent, ast.Expr):
        return 'ignored'
    if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        target = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
        return 'assigned_to:' + ','.join((_analysis_unparse(item) for item in target))
    if isinstance(parent, ast.Await):
        return 'awaited'
    if isinstance(parent, ast.Call):
        return 'passed_to:' + _analysis_callee(parent.func)
    if isinstance(parent, ast.Attribute):
        return 'attribute_chain:' + _analysis_unparse(parent)
    if isinstance(parent, ast.Subscript):
        return 'indexed:' + _analysis_unparse(parent)
    if isinstance(parent, (ast.If, ast.While, ast.Compare, ast.BoolOp)):
        return 'used_in_condition:' + _analysis_unparse(parent)
    return 'other:' + type(parent).__name__ if parent is not None else 'unknown'

def _control_context(node: ast.AST, limit: int=4) -> List[str]:
    result: List[str] = []
    parent = getattr(node, '_h2_parent', None)
    while parent is not None and len(result) < limit:
        if isinstance(parent, ast.If):
            result.append('if ' + _analysis_unparse(parent.test))
        elif isinstance(parent, ast.Try):
            handlers = [_analysis_unparse(item.type) if item.type is not None else 'bare' for item in parent.handlers]
            result.append('try/except ' + ','.join(handlers))
        elif isinstance(parent, (ast.For, ast.AsyncFor)):
            result.append('for ' + _analysis_unparse(parent.target) + ' in ' + _analysis_unparse(parent.iter))
        elif isinstance(parent, (ast.With, ast.AsyncWith)):
            result.append('with ' + ', '.join((_analysis_unparse(item.context_expr) for item in parent.items)))
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        parent = getattr(parent, '_h2_parent', None)
    return result

def _generated_imports(tree: ast.AST) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                result.append({'name': alias.asname or alias.name.split('.', 1)[0], 'kind': 'import', 'module': alias.name, 'line': node.lineno, 'source': 'generated_code'})
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                result.append({'name': alias.asname or alias.name, 'kind': 'from_import', 'module': node.module or '', 'imported_name': alias.name, 'level': node.level, 'line': node.lineno, 'source': 'generated_code'})
    return result

def _local_function_names(tree: ast.AST) -> set[str]:
    top_functions = [node for node in getattr(tree, 'body', []) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    result: set[str] = set()
    for function in top_functions:
        for node in ast.walk(function):
            if node is not function and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result.add(node.name)
    return result

def extract_generated_calls(code: str, target_name: str='') -> Dict[str, Any]:
    """Extract project-looking call sites without deciding their correctness."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {'parse_error': str(exc).splitlines()[0], 'calls': [], 'generated_imports': []}
    _analysis_set_parents(tree)
    local_functions = _local_function_names(tree)
    records: List[Dict[str, Any]] = []
    for node in sorted((item for item in ast.walk(tree) if isinstance(item, ast.Call)), key=lambda item: (int(getattr(item, 'lineno', 0)), int(getattr(item, 'col_offset', 0)))):
        callee = _analysis_callee(node.func)
        terminal = terminal_name(callee.replace('()', ''))
        if not terminal or terminal in BUILTIN_CALLS or terminal == target_name or (isinstance(node.func, ast.Name) and terminal in local_functions):
            continue
        receiver = _analysis_callee(node.func.value) if isinstance(node.func, ast.Attribute) else ''
        records.append({'call_id': f'C{len(records) + 1}', 'line': int(getattr(node, 'lineno', 0)), 'column': int(getattr(node, 'col_offset', 0)), 'call_expression': _analysis_unparse(node), 'callee': callee, 'terminal': terminal, 'receiver': receiver, 'positional_args': [_analysis_unparse(item) for item in node.args], 'keyword_args': [{'name': item.arg, 'value': _analysis_unparse(item.value)} for item in node.keywords], 'result_handling': _result_handling(node), 'control_context': _control_context(node), 'source_excerpt': _analysis_source_excerpt(code, int(getattr(node, 'lineno', 0)))})
    return {'parse_error': None, 'calls': records, 'generated_imports': _generated_imports(tree)}

def _module_matches(actual: str, expected: str) -> bool:
    actual, expected = (str(actual or '').strip('.'), str(expected or '').strip('.'))
    return bool(actual and expected) and (actual == expected or actual.endswith('.' + expected) or expected.endswith('.' + actual))

def _import_map(target: Mapping[str, Any], generated_imports: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    values = [dict(item) for item in target.get('module_bindings', []) or [] if isinstance(item, Mapping)] + [dict(item) for item in generated_imports if isinstance(item, Mapping)]
    result: Dict[str, List[Dict[str, Any]]] = {}
    for item in values:
        name = str(item.get('name', '') or '')
        if name:
            result.setdefault(name, []).append(item)
    return result

def _candidate_binding(call: Mapping[str, Any], api: CatalogApi, target: Mapping[str, Any], imports: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    callee = str(call.get('callee', '') or '')
    receiver = str(call.get('receiver', '') or '')
    owner = str(target.get('class', '') or '')
    parents = {str(item) for item in target.get('parents', []) or []}
    target_module = str(target.get('module', '') or '')
    if receiver in {'self', 'cls'} and api.owner == owner:
        return 'exact_same_owner'
    if receiver.startswith('super()') and api.owner in parents:
        return 'exact_parent_owner'
    if receiver and receiver == api.owner:
        return 'exact_owner_qualified'
    root = callee.split('.', 1)[0]
    for binding in imports.get(root, []):
        kind = str(binding.get('kind', '') or '')
        module = str(binding.get('module', '') or '')
        if kind == 'from_import':
            imported = str(binding.get('imported_name', '') or '')
            if imported == api.name and _module_matches(module, api.module):
                return 'exact_import'
        elif kind == 'import' and receiver.startswith(root) and _module_matches(module, api.module):
            return 'exact_import'
    if not receiver and (not api.owner) and _module_matches(api.module, target_module):
        return 'strong_same_module'
    return 'supporting_terminal_only'

def _signature_compatibility(call: Mapping[str, Any], api: CatalogApi) -> Dict[str, Any]:
    parameters = [str(value) for value in api.parameters if str(value) not in {'self', 'cls'}]
    required = [str(value) for value in api.required_parameters if str(value) not in {'self', 'cls'}]
    has_varargs = any((value.startswith('*') and (not value.startswith('**')) for value in parameters))
    has_varkw = any((value.startswith('**') for value in parameters))
    named_parameters = {value.lstrip('*') for value in parameters if value and (not value.startswith('*'))}
    keyword_names = [str(item.get('name')) for item in call.get('keyword_args', []) or [] if item.get('name') is not None]
    positional_args = [str(value) for value in call.get('positional_args', []) or []]
    positional_uncertain = any((value.lstrip().startswith('*') for value in positional_args))
    positional_count = len([value for value in positional_args if not value.lstrip().startswith('*')])
    unsupported_keywords = [] if has_varkw else sorted((name for name in keyword_names if name not in named_parameters))
    satisfied = set(keyword_names)
    ordered_named = [value for value in parameters if value and (not value.startswith('*'))]
    satisfied.update(ordered_named[:positional_count])
    missing_required = sorted((value for value in required if not value.startswith('*') and value not in satisfied))
    too_many_positional = bool(not positional_uncertain and (not has_varargs) and (positional_count > len(ordered_named)))
    compatible = not unsupported_keywords and (not missing_required) and (not too_many_positional)
    return {'compatible': compatible, 'positional_count': positional_count, 'positional_uncertain': positional_uncertain, 'parameters': parameters, 'required_parameters': required, 'unsupported_keywords': unsupported_keywords, 'missing_required_parameters': missing_required, 'too_many_positional': too_many_positional}

def resolve_call_candidates(call: Mapping[str, Any], catalog: ExistingApiCatalog, target: Mapping[str, Any], generated_imports: Sequence[Mapping[str, Any]], max_candidates: int=5, max_source_lines: int=60) -> List[Dict[str, Any]]:
    imports = _import_map(target, generated_imports)
    callee = str(call.get('callee', '') or '')
    root = callee.split('.', 1)[0]
    candidate_names = {str(call.get('terminal', '') or '')}
    for binding in imports.get(root, []):
        if str(binding.get('kind', '') or '') == 'from_import':
            imported = str(binding.get('imported_name', '') or '')
            if imported:
                candidate_names.add(imported)
    candidates: List[Tuple[int, int, str, CatalogApi, Dict[str, Any]]] = []
    for api in catalog.apis:
        if api.name not in candidate_names:
            continue
        basis = _candidate_binding(call, api, target, imports)
        compatibility = _signature_compatibility(call, api)
        candidates.append((BINDING_PRIORITY[basis], int(not compatibility['compatible']), basis, api, compatibility))
    candidates.sort(key=lambda item: (item[0], item[1], item[3].relative_path, item[3].qualified_name, item[3].api_id))
    result = []
    for _, _, basis, api, compatibility in candidates[:max(0, max_candidates)]:
        summary = api_summary(api, max_source_lines)
        summary['binding_basis'] = basis
        summary['binding_confidence'] = 'exact' if basis.startswith('exact_') else 'strong' if basis.startswith('strong_') else 'supporting_only'
        summary['signature_compatibility'] = compatibility
        result.append(summary)
    return result

def _usage_binding(call: Mapping[str, Any], caller: CatalogApi, candidate: CatalogApi) -> str:
    receiver = str(call.get('receiver', '') or '')
    if receiver in {'self', 'cls'} and caller.owner and (caller.owner == candidate.owner):
        return 'exact_same_owner'
    if receiver.startswith('super()') and candidate.owner in set(caller.direct_parents):
        return 'exact_parent_owner'
    if receiver == candidate.owner and candidate.owner:
        return 'exact_owner_qualified'
    if not receiver and (not candidate.owner) and _module_matches(caller.module, candidate.module):
        return 'strong_same_module'
    module_tail = candidate.module.rsplit('.', 1)[-1] if candidate.module else ''
    if receiver and module_tail and (receiver.rsplit('.', 1)[-1] == module_tail):
        return 'strong_module_qualified'
    return 'supporting_terminal_only'

def _calls_in_source(source: str) -> List[Dict[str, Any]]:
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return []
    _analysis_set_parents(tree)
    result = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = _analysis_callee(node.func)
        result.append({'line': int(getattr(node, 'lineno', 0)), 'call_expression': _analysis_unparse(node), 'callee': callee, 'terminal': terminal_name(callee.replace('()', '')), 'receiver': _analysis_callee(node.func.value) if isinstance(node.func, ast.Attribute) else '', 'positional_count': len(node.args), 'positional_args': [_analysis_unparse(item) for item in node.args], 'keyword_names': [item.arg if item.arg is not None else '**' for item in node.keywords], 'keyword_args': [{'name': item.arg, 'value': _analysis_unparse(item.value)} for item in node.keywords], 'result_handling': _result_handling(node), 'control_context': _control_context(node), 'source_excerpt': _analysis_source_excerpt(textwrap.dedent(source), int(getattr(node, 'lineno', 0)))})
    return result

def _relation_rank(caller: CatalogApi, target: Mapping[str, Any]) -> Tuple[int, str]:
    target_file = str(target.get('file_path', '') or '').replace('\\', '/').lstrip('./')
    target_owner = str(target.get('class', '') or '')
    parents = {str(item) for item in target.get('parents', []) or []}
    if caller.relative_path == target_file and caller.owner == target_owner and target_owner:
        return (0, 'same_class')
    if caller.relative_path == target_file:
        return (1, 'same_file')
    if caller.owner and caller.owner in parents:
        return (2, 'parent_class')
    if _module_matches(caller.module, str(target.get('module', '') or '')):
        return (3, 'same_module')
    return (4, 'repository')

def find_usage_sites(catalog: ExistingApiCatalog, candidate: CatalogApi, target: Mapping[str, Any], limit: int=8) -> List[Dict[str, Any]]:
    ranked: List[Tuple[int, int, int, Dict[str, Any]]] = []
    for order, caller in enumerate(catalog.apis):
        if caller.api_id == candidate.api_id or candidate.name not in {terminal_name(item) for item in caller.calls}:
            continue
        relation_priority, relation = _relation_rank(caller, target)
        for site in _calls_in_source(caller.source_code):
            if site['terminal'] != candidate.name:
                continue
            basis = _usage_binding(site, caller, candidate)
            basis_priority = 0 if basis.startswith('exact_') else 1 if basis.startswith('strong_') else 2
            record = {'evidence_id': f"usage:{candidate.api_id}:{caller.api_id}:{site['line']}", 'api_id': candidate.api_id, 'caller_api_id': caller.api_id, 'caller': caller.qualified_name, 'caller_file': caller.relative_path, 'caller_relation': relation, 'binding_basis': basis, 'binding_confidence': 'exact' if basis.startswith('exact_') else 'strong' if basis.startswith('strong_') else 'supporting_only', **site}
            ranked.append((basis_priority, relation_priority, order, record))
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]['line']))
    return [item[3] for item in ranked[:max(0, limit)]]

def summarize_usage_patterns(sites: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    reliable = [item for item in sites if item.get('binding_confidence') in {'exact', 'strong'}]
    source = reliable or list(sites)

    def counts(values: Iterable[str]) -> Dict[str, int]:
        return dict(sorted(Counter(values).items(), key=lambda item: (-item[1], item[0])))
    return {'total_sites': len(sites), 'reliable_sites': len(reliable), 'supporting_only_sites': len(sites) - len(reliable), 'aggregation_basis': 'exact_or_strong' if reliable else 'supporting_only', 'receiver_forms': counts((str(item.get('receiver', '') or '<bare>') for item in source)), 'positional_arg_counts': counts((str(item.get('positional_count', 0)) for item in source)), 'keyword_name_sets': counts((','.join(sorted((str(value) for value in item.get('keyword_names', []) or []))) or '<none>' for item in source)), 'result_handling': counts((str(item.get('result_handling', 'unknown')) for item in source)), 'guarded_sites': sum((bool(item.get('control_context')) for item in source)), 'unguarded_sites': sum((not bool(item.get('control_context')) for item in source)), 'warning': 'Frequencies describe observed project usage; they are not a correctness oracle.'}

def build_contract_contrast(call: Mapping[str, Any], candidate: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    generated_keywords = sorted((str(item.get('name')) for item in call.get('keyword_args', []) or [] if item.get('name') is not None))
    generated = {'receiver': str(call.get('receiver', '') or '<bare>'), 'positional_count': len(call.get('positional_args', []) or []), 'keyword_names': generated_keywords, 'result_handling': str(call.get('result_handling', 'unknown'))}
    if not candidate:
        return {'generated': generated, 'definition': None, 'observed_usage': None, 'differences': ['API binding unresolved; no definition-backed contract comparison is available.'], 'static_correctness_verdict': False}
    compatibility = dict(candidate.get('signature_compatibility', {}) or {})
    pattern = dict(candidate.get('usage_pattern', {}) or {})
    differences: List[str] = []
    for name in compatibility.get('unsupported_keywords', []) or []:
        differences.append(f'unsupported keyword `{name}` is absent from the resolved API parameters')
    for name in compatibility.get('missing_required_parameters', []) or []:
        differences.append(f'required parameter `{name}` is not visibly supplied')
    if compatibility.get('too_many_positional'):
        differences.append('generated call supplies more positional arguments than the resolved signature accepts')
    confidence = str(candidate.get('binding_confidence', '') or '')
    if confidence == 'supporting_only':
        differences.append('receiver/import binding is supporting-only and remains ambiguous')
    observed_results = set((pattern.get('result_handling') or {}).keys())
    if observed_results and generated['result_handling'] not in observed_results:
        differences.append('generated result handling is not present in the reliable sampled project usages')
    observed_keywords = set((pattern.get('keyword_name_sets') or {}).keys())
    generated_keyword_set = ','.join(generated_keywords) or '<none>'
    if observed_keywords and generated_keyword_set not in observed_keywords:
        differences.append('generated keyword set is not present in the reliable sampled project usages')
    return {'generated': generated, 'definition': {'api_id': candidate.get('api_id'), 'signature': candidate.get('signature'), 'binding_basis': candidate.get('binding_basis'), 'binding_confidence': confidence, 'signature_compatibility': compatibility}, 'observed_usage': pattern, 'differences': differences, 'static_correctness_verdict': False}

def _analysis_build_h2_evidence(code: str, catalog: ExistingApiCatalog, target: Mapping[str, Any], *, max_candidates_per_call: int=5, max_calls: int=24, max_usage_sites_per_api: int=8, max_total_usage_sites: int=40, max_source_lines: int=60, selected_call_ids: Optional[Sequence[str]]=None) -> Dict[str, Any]:
    extracted = extract_generated_calls(code, str(target.get('name', '') or ''))
    call_records: List[Dict[str, Any]] = []
    remaining_sites = max(0, max_total_usage_sites)
    api_by_id = {item.api_id: item for item in catalog.apis}
    allowed_ids = {str(value) for value in selected_call_ids or [] if value}
    selected_calls = [item for item in extracted['calls'] if not allowed_ids or str(item.get('call_id', '')) in allowed_ids][:max(0, max_calls)]
    for call_index, call in enumerate(selected_calls):
        candidates = resolve_call_candidates(call, catalog, target, extracted['generated_imports'], max_candidates=max_candidates_per_call, max_source_lines=max_source_lines)
        enriched_candidates = []
        calls_remaining = max(1, len(selected_calls) - call_index)
        fair_call_budget = max(0, remaining_sites // calls_remaining)
        if remaining_sites and fair_call_budget == 0:
            fair_call_budget = 1
        per_candidate_budget = max(1, fair_call_budget // max(1, len(candidates))) if fair_call_budget else 0
        call_sites_used = 0
        for candidate_summary in candidates:
            api = api_by_id.get(str(candidate_summary.get('api_id', '')))
            limit = min(max_usage_sites_per_api, per_candidate_budget, max(0, fair_call_budget - call_sites_used))
            sites = find_usage_sites(catalog, api, target, limit=limit) if api is not None and limit > 0 else []
            call_sites_used += len(sites)
            enriched = {**candidate_summary, 'definition_evidence_id': f"definition:{candidate_summary.get('api_id', '')}", 'binding_evidence_id': f"binding:{call['call_id']}:{candidate_summary.get('api_id', '')}:{candidate_summary.get('binding_basis', '')}", 'usage_sites': sites, 'usage_pattern': summarize_usage_patterns(sites)}
            enriched_candidates.append(enriched)
        remaining_sites -= call_sites_used
        exact_count = sum((item['binding_confidence'] == 'exact' for item in candidates))
        strong_count = sum((item['binding_confidence'] == 'strong' for item in candidates))
        binding_status = 'unresolved' if not candidates else 'exact' if exact_count == 1 and candidates[0]['binding_confidence'] == 'exact' else 'strong' if exact_count == 0 and strong_count == 1 and (candidates[0]['binding_confidence'] == 'strong') else 'ambiguous'
        primary = enriched_candidates[0] if enriched_candidates else None
        call_records.append({**call, 'generated_evidence_id': f"generated:{call['call_id']}", 'binding_status': binding_status, 'binding_evidence_id': f"binding:{call['call_id']}:{binding_status}", 'candidates': enriched_candidates, 'contract_contrast': build_contract_contrast(call, primary)})
    return {'parse_error': extracted['parse_error'], 'generated_imports': extracted['generated_imports'], 'calls': call_records, 'project_call_count': len(call_records), 'extracted_project_call_count': len(extracted['calls']), 'calls_truncated': len(extracted['calls']) > len(selected_calls), 'resolved_call_count': sum((item['binding_status'] in {'exact', 'strong'} for item in call_records)), 'ambiguous_call_count': sum((item['binding_status'] == 'ambiguous' for item in call_records)), 'unresolved_call_count': sum((item['binding_status'] == 'unresolved' for item in call_records)), 'usage_site_count': sum((len(candidate.get('usage_sites', [])) for call in call_records for candidate in call.get('candidates', []))), 'static_analysis_only': True}


# Source: tfidf
_WORD_RE = re.compile('[A-Za-z_][A-Za-z_0-9]*')

_CAMEL_BOUNDARY_RE = re.compile('([a-z0-9])([A-Z])')

_STOP_WORDS = {'self', 'cls', 'true', 'false', 'none', 'def', 'class', 'return', 'if', 'else', 'elif', 'for', 'while', 'try', 'except', 'finally', 'with', 'from', 'import', 'as', 'in', 'is', 'not', 'and', 'or', 'lambda', 'yield', 'raise', 'pass', 'break', 'continue', 'async', 'await', 'the', 'a', 'an', 'to', 'of', 'this', 'that', 'it', 'be', 'by', 'on', 'at', 'into', 'using', 'used', 'use'}

def _split_words(text: str) -> list[str]:
    result: list[str] = []
    for raw in _WORD_RE.findall(str(text or '')):
        snake = _CAMEL_BOUNDARY_RE.sub('\\1_\\2', raw)
        lowered = raw.lower().strip('_')
        if len(lowered) > 1 and lowered not in _STOP_WORDS and (not keyword.iskeyword(lowered)):
            result.append(lowered)
        for part in re.split('_+', snake):
            part = part.lower()
            if len(part) > 1 and part not in _STOP_WORDS and (not keyword.iskeyword(part)):
                result.append(part)
    return result

def _source_search_text(source: str) -> str:
    """Return source for the regex tokenizer without executing or parsing it."""
    return str(source or '')

def _api_text(api: Any) -> str:
    return '\n'.join((str(getattr(api, 'qualified_name', '') or ''), str(getattr(api, 'name', '') or ''), str(getattr(api, 'signature', '') or ''), str(getattr(api, 'docstring', '') or ''), _source_search_text(str(getattr(api, 'source_code', '') or ''))))

def _query_text(code: str, target: Mapping[str, Any]) -> str:
    return '\n'.join((str(target.get('signature', '') or ''), str(target.get('docstring', '') or ''), _source_search_text(code)))

def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f'{prefix}.{node.attr}' if prefix else node.attr
    return ''

def _compact_ast_facts(source: str) -> Dict[str, Any]:
    calls: list[str] = []
    raises: list[str] = []
    returns: list[str] = []
    try:
        tree = ast.parse(textwrap.dedent(str(source or '')))
    except (IndentationError, SyntaxError, ValueError) as exc:
        return {'called_apis': [], 'raises': [], 'return_shape': 'unknown', 'ast_parse_error': f'{type(exc).__name__}: {exc}'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name:
                calls.append(name)
        elif isinstance(node, ast.Raise) and node.exc is not None:
            raised = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = _call_name(raised)
            if name:
                raises.append(name)
        elif isinstance(node, ast.Return):
            if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
                returns.append('none')
            elif isinstance(node.value, ast.Call):
                returns.append('call')
            elif isinstance(node.value, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                returns.append('collection')
            elif isinstance(node.value, ast.Name):
                returns.append('name')
            elif isinstance(node.value, ast.Attribute):
                returns.append('attribute')
            else:
                returns.append(type(node.value).__name__.lower())
    return {'called_apis': list(dict.fromkeys(calls)), 'raises': list(dict.fromkeys(raises)), 'return_shape': '+'.join(sorted(set(returns))) if returns else 'implicit_none', 'ast_parse_error': ''}

def _target_api_ids(catalog: Any) -> set[str]:
    return {str(getattr(api, 'api_id', '') or '') for api in getattr(catalog, 'target_identities', []) or [] if str(getattr(api, 'api_id', '') or '')}

def _tfidf_scores(query_tokens: Iterable[str], documents: list[Counter[str]]) -> list[float]:
    query = Counter(query_tokens)
    if not query or not documents:
        return [0.0] * len(documents)
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    count = len(documents)

    def idf(term: str) -> float:
        return math.log((count + 1.0) / (document_frequency.get(term, 0) + 1.0)) + 1.0
    query_weights = {term: (1.0 + math.log(freq)) * idf(term) for term, freq in query.items()}
    query_norm = math.sqrt(sum((weight * weight for weight in query_weights.values()))) or 1.0
    scores: list[float] = []
    for document in documents:
        dot = 0.0
        norm = 0.0
        for term, freq in document.items():
            weight = (1.0 + math.log(freq)) * idf(term)
            norm += weight * weight
            dot += weight * query_weights.get(term, 0.0)
        scores.append(dot / (query_norm * (math.sqrt(norm) or 1.0)))
    return scores

def build_h1_tfidf_evidence(code: str, target: Mapping[str, Any], catalog: Any, *, top_k: int=20, full_source_top_k: int=5) -> Dict[str, Any]:
    """Retrieve repository APIs whose contract/source vocabulary matches the target code."""
    if top_k < 1:
        raise ValueError('top_k must be positive')
    if full_source_top_k < 0 or full_source_top_k > top_k:
        raise ValueError('full_source_top_k must satisfy 0 <= full_source_top_k <= top_k')
    excluded_ids = _target_api_ids(catalog)
    excluded_objects = {id(api) for api in getattr(catalog, 'target_identities', []) or []}
    apis = [api for api in getattr(catalog, 'apis', []) or [] if id(api) not in excluded_objects and str(getattr(api, 'api_id', '') or '') not in excluded_ids]
    document_tokens = [Counter(_split_words(_api_text(api))) for api in apis]
    query_tokens = _split_words(_query_text(code, target))
    scores = _tfidf_scores(query_tokens, document_tokens)
    ranked = sorted(((score, str(getattr(api, 'api_id', '') or ''), api) for score, api in zip(scores, apis)), key=lambda item: (-item[0], item[1]))
    positive = [item for item in ranked if item[0] > 0.0][:top_k]
    candidates = []
    for rank, (score, api_id, api) in enumerate(positive, 1):
        source = str(getattr(api, 'source_code', '') or '')
        candidates.append({'evidence_id': f'H1A{rank}', 'api_id': api_id, 'rank': rank, 'tfidf_score': round(float(score), 8), 'include_source_in_diagnosis': rank <= full_source_top_k, 'qualified_name': str(getattr(api, 'qualified_name', '') or ''), 'name': str(getattr(api, 'name', '') or ''), 'kind': str(getattr(api, 'kind', '') or ''), 'signature': str(getattr(api, 'signature', '') or ''), 'module': str(getattr(api, 'module', '') or ''), 'owner': str(getattr(api, 'owner', '') or ''), 'file_path': str(getattr(api, 'relative_path', '') or ''), 'docstring': str(getattr(api, 'docstring', '') or ''), 'parameters': list(getattr(api, 'parameters', []) or []), 'required_parameters': list(getattr(api, 'required_parameters', []) or []), 'frequency': int(getattr(api, 'frequency', 0) or 0), **_compact_ast_facts(source), 'source': source})
    return {'strategy': 'tfidf_semantic_api_retrieval', 'query_fields': ['target_signature', 'target_docstring', 'generated_code'], 'top_k': top_k, 'full_source_top_k': full_source_top_k, 'indexed_api_count': len(apis), 'excluded_target_api_count': len(excluded_ids), 'query_token_count': len(query_tokens), 'candidate_count': len(candidates), 'candidate_pool': candidates}


# Source: usage
def _normalized_path(value: Any) -> str:
    return str(value or '').replace('\\', '/').lstrip('./')

def _same_path(left: Any, right: Any) -> bool:
    first, second = (_normalized_path(left), _normalized_path(right))
    return bool(first and second) and (first == second or first.endswith('/' + second) or second.endswith('/' + first))

def _signature_name(value: Any) -> str:
    signature = str(value or '').strip()
    if signature.startswith(('def ', 'async def ')):
        signature = signature.split('def ', 1)[1]
    return signature.split('(', 1)[0].strip().rsplit('.', 1)[-1]

def _is_target_record(record: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
    target_name = str(target.get('name', '') or _signature_name(target.get('signature', '')))
    return bool(target_name) and _signature_name(record.get('function_signature', '')) == target_name and _same_path(record.get('file_path', ''), target.get('file_path', ''))

def _usage_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ''
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__

def _usage_callee(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = _usage_callee(node.value)
        return f'{left}.{node.attr}' if left else node.attr
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'super'):
        return 'super()'
    return _usage_unparse(node)

def _usage_source_excerpt(source: str, line: int, radius: int=2) -> str:
    lines = source.splitlines()
    return '\n'.join(lines[max(0, line - radius - 1):min(len(lines), line + radius)])

def _stable_caller_id(record: Mapping[str, Any]) -> str:
    identity = '\x00'.join((_normalized_path(record.get('file_path', '')), str(record.get('function_signature', '') or '')))
    return 'indexed-caller:' + hashlib.sha1(identity.encode('utf-8')).hexdigest()[:16]

def _relation(record: Mapping[str, Any], target: Mapping[str, Any]) -> tuple[int, str]:
    caller_path = _normalized_path(record.get('file_path', ''))
    target_path = _normalized_path(target.get('file_path', ''))
    if _same_path(caller_path, target_path):
        return (0, 'same_file')
    caller_parent = caller_path.rsplit('/', 1)[0] if '/' in caller_path else ''
    target_parent = target_path.rsplit('/', 1)[0] if '/' in target_path else ''
    if caller_parent and caller_parent == target_parent:
        return (1, 'same_directory')
    return (2, 'indexed_repository_context')

@dataclass(frozen=True)
class InternalUsageIndex:
    source_path: Path
    callers_by_api_id: Mapping[str, Sequence[Mapping[str, Any]]]
    record_count: int
    indexed_api_count: int

    def find_usage_sites(self, candidate: Any, target: Mapping[str, Any], limit: int=3) -> list[Dict[str, Any]]:
        """Parse only callers pre-associated with candidate.api_id and return bounded call sites."""
        if limit <= 0:
            return []
        api_id = str(getattr(candidate, 'api_id', '') or '')
        candidate_name = str(getattr(candidate, 'name', '') or '')
        owner = str(getattr(candidate, 'owner', '') or '')
        accepted_names = {candidate_name}
        if candidate_name in {'__new__', '__init__'} and owner:
            accepted_names.add(owner)
        accepted_names.discard('')
        ranked = []
        for order, record in enumerate(self.callers_by_api_id.get(api_id, ())):
            relation_priority, relation_name = _relation(record, target)
            ranked.append((relation_priority, order, relation_name, record))
        ranked.sort(key=lambda item: (item[0], item[1]))
        result: list[Dict[str, Any]] = []
        for _, _, relation_name, record in ranked:
            source = textwrap.dedent(str(record.get('source_code', '') or ''))
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            caller_id = _stable_caller_id(record)
            for node in sorted((item for item in ast.walk(tree) if isinstance(item, ast.Call)), key=lambda item: (int(getattr(item, 'lineno', 0)), int(getattr(item, 'col_offset', 0)))):
                callee = _usage_callee(node.func)
                if terminal_name(callee.replace('()', '')) not in accepted_names:
                    continue
                line = int(getattr(node, 'lineno', 0) or 0)
                result.append({'evidence_id': f'usage:{api_id}:{caller_id}:{line}', 'api_id': api_id, 'caller_api_id': caller_id, 'caller': str(record.get('function_signature', '') or ''), 'caller_file': _normalized_path(record.get('file_path', '')), 'caller_relation': relation_name, 'binding_basis': 'precomputed_exact_api_id', 'binding_confidence': 'exact_index_relation', 'line': line, 'column': int(getattr(node, 'col_offset', 0) or 0), 'call_expression': _usage_unparse(node), 'callee': callee, 'receiver': _usage_callee(node.func.value) if isinstance(node.func, ast.Attribute) else '', 'positional_args': [_usage_unparse(item) for item in node.args], 'keyword_args': [{'name': item.arg, 'value': _usage_unparse(item.value)} for item in node.keywords], 'source_excerpt': _usage_source_excerpt(source, line), 'caller_source': source})
                if len(result) >= limit:
                    return result
        return result

def load_internal_usage_index(directory: Path, instance_id: str, target: Mapping[str, Any]) -> InternalUsageIndex:
    """Load one instance's saved internal-import relationships and index them by exact API ID."""
    source_path = Path(directory) / f'{instance_id}.json'
    if not source_path.is_file():
        raise FileNotFoundError(f'internal usage index not found: {source_path}')
    payload = json.loads(source_path.read_text(encoding='utf-8'))
    if not isinstance(payload, list):
        raise ValueError(f'internal usage index must be a top-level list: {source_path}')
    callers_by_api_id: Dict[str, list[Mapping[str, Any]]] = {}
    seen_by_api_id: Dict[str, set[tuple[str, str]]] = {}
    valid_records = 0
    for raw in payload:
        if not isinstance(raw, Mapping):
            continue
        record = dict(raw)
        signature = str(record.get('function_signature', '') or '')
        source = str(record.get('source_code', '') or '')
        file_path = _normalized_path(record.get('file_path', ''))
        apis = record.get('source_code_apis', []) or []
        if not signature or not source.strip() or (not file_path) or (not isinstance(apis, list)):
            continue
        if _is_target_record(record, target):
            continue
        valid_records += 1
        caller_key = (file_path, signature)
        for api in apis:
            if not isinstance(api, Mapping):
                continue
            api_id = str(api.get('api_id', '') or '')
            if not api_id:
                continue
            seen = seen_by_api_id.setdefault(api_id, set())
            if caller_key in seen:
                continue
            seen.add(caller_key)
            callers_by_api_id.setdefault(api_id, []).append(record)
    return InternalUsageIndex(source_path=source_path, callers_by_api_id=callers_by_api_id, record_count=valid_records, indexed_api_count=len(callers_by_api_id))


# Source: static
def _bounded_source(source: str, max_lines: int) -> str:
    lines = str(source or '').splitlines()
    kept = lines[:max(0, max_lines)]
    suffix = f'\n# ... {len(lines) - len(kept)} more lines' if len(lines) > len(kept) else ''
    return '\n'.join(kept) + suffix

def _usage_example(site: Mapping[str, Any], caller_by_id: Mapping[str, Any], max_source_lines: int) -> Dict[str, Any]:
    caller_id = str(site.get('caller_api_id', '') or '')
    caller = caller_by_id.get(caller_id)
    caller_source = str(site.get('caller_source', '') or getattr(caller, 'source_code', ''))
    return {'evidence_id': str(site.get('evidence_id', '') or f"usage:{caller_id}:{site.get('line', '')}"), 'caller_api_id': caller_id, 'caller': str(site.get('caller', '') or ''), 'caller_file': str(site.get('caller_file', '') or ''), 'line': int(site.get('line', 0) or 0), 'call_expression': str(site.get('call_expression', '') or ''), 'source_excerpt': str(site.get('source_excerpt', '') or ''), 'caller_source': _bounded_source(caller_source, max_source_lines)}

def build_h2_evidence(code: str, catalog: Any, target: Mapping[str, Any], usage_index: InternalUsageIndex, *, max_calls: int=24, max_definitions_per_call: int=5, max_usage_examples_per_api: int=3, max_source_lines: int=60) -> Dict[str, Any]:
    """Collect called API definitions and non-target usage examples."""
    extracted = extract_generated_calls(code, str(target.get('name', '') or ''))
    caller_by_id = {api.api_id: api for api in catalog.apis if api.api_id}
    calls: List[Dict[str, Any]] = []
    for call in list(extracted.get('calls', []) or [])[:max(0, max_calls)]:
        candidates = resolve_call_candidates(call, catalog, target, extracted.get('generated_imports', []) or [], max_candidates=max_definitions_per_call, max_source_lines=max_source_lines)
        definitions = []
        for candidate in candidates:
            api_id = str(candidate.get('api_id', '') or '')
            api = caller_by_id.get(api_id)
            sites = usage_index.find_usage_sites(api, target, limit=max_usage_examples_per_api) if api is not None else []
            definitions.append({'api_id': api_id, 'definition_evidence_id': f'definition:{api_id}', 'qualified_name': str(candidate.get('qualified_name', '') or ''), 'name': str(candidate.get('name', '') or ''), 'kind': str(candidate.get('kind', '') or ''), 'signature': str(candidate.get('signature', '') or ''), 'module': str(candidate.get('module', '') or ''), 'owner': str(candidate.get('owner', '') or ''), 'file_path': str(candidate.get('file_path', '') or ''), 'docstring': str(candidate.get('docstring', '') or ''), 'source': str(candidate.get('source', '') or ''), 'usage_examples': [_usage_example(site, caller_by_id, max_source_lines) for site in sites]})
        calls.append({'call_id': str(call.get('call_id', '') or ''), 'generated_evidence_id': f"generated:{call.get('call_id', '')}", 'line': int(call.get('line', 0) or 0), 'call_expression': str(call.get('call_expression', '') or ''), 'callee': str(call.get('callee', '') or ''), 'receiver': str(call.get('receiver', '') or ''), 'positional_args': list(call.get('positional_args', []) or []), 'keyword_args': list(call.get('keyword_args', []) or []), 'source_excerpt': str(call.get('source_excerpt', '') or ''), 'api_definitions': definitions})
    return {'strategy': 'generated_calls_with_api_definitions_and_non_target_usage_examples', 'usage_source': 'indexed_internal_imports', 'usage_index_source': str(usage_index.source_path), 'usage_index_record_count': usage_index.record_count, 'usage_index_api_count': usage_index.indexed_api_count, 'parse_error': extracted.get('parse_error'), 'generated_imports': list(extracted.get('generated_imports', []) or []), 'calls': calls, 'call_count': len(calls), 'api_definition_count': sum((len(call.get('api_definitions', [])) for call in calls)), 'usage_example_count': sum((len(definition.get('usage_examples', [])) for call in calls for definition in call.get('api_definitions', [])))}

def build_all_evidence(code: str, target: Mapping[str, Any], catalog: Any, usage_index: InternalUsageIndex, *, instance_id: str, h1_top_k: int=20, h1_full_source_top_k: int=5, max_calls: int=24, max_definitions_per_call: int=5, max_usage_examples_per_api: int=3, max_api_source_lines: int=60) -> Dict[str, Any]:
    return {'h1_evidence': build_h1_tfidf_evidence(code, target, catalog, top_k=h1_top_k, full_source_top_k=h1_full_source_top_k), 'h2_evidence': build_h2_evidence(code, catalog, target, usage_index, max_calls=max_calls, max_definitions_per_call=max_definitions_per_call, max_usage_examples_per_api=max_usage_examples_per_api, max_source_lines=max_api_source_lines)}


# Source: data_io
def load_json_or_jsonl(path: str | Path) -> Any:
    text = Path(path).read_text(encoding='utf-8')
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if parsed is not None:
        if isinstance(parsed, dict) and 'instance_id' in parsed and (not any((isinstance(parsed.get(key), list) for key in ('results', 'source_apis')))):
            return [parsed]
        return parsed
    return [json.loads(line) for line in text.splitlines() if line.strip()]

def records_by_id(raw: Any, value_field: str='') -> Dict[str, Any]:
    if isinstance(raw, dict) and isinstance(raw.get('results'), list):
        raw = raw['results']
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items()}
    result: Dict[str, Any] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        instance_id = str(item.get('instance_id', '') or '')
        if instance_id:
            result[instance_id] = item.get(value_field) if value_field else item
    return result

def generated_code_by_id(raw: Any) -> Dict[str, str]:
    return {instance_id: value for instance_id, value in records_by_id(raw, value_field='code').items() if isinstance(value, str)}

def load_instance_ids(path: str | Path) -> set[str]:
    """Load an explicit repair allowlist from HumanEvo JSON or JSONL."""
    raw = load_json_or_jsonl(path)
    records = raw['results'] if isinstance(raw, dict) and isinstance(raw.get('results'), list) else raw['instances'] if isinstance(raw, dict) and isinstance(raw.get('instances'), list) else raw
    result = set()
    for item in records if isinstance(records, list) else []:
        if not isinstance(item, dict):
            continue
        instance_id = str(item.get('instance_id', '') or '')
        if instance_id:
            result.add(instance_id)
    return result

def recommendations_by_id(raw: Any) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for instance_id, item in records_by_id(raw).items():
        values: List[Dict[str, Any]] = []
        if isinstance(item, list):
            values = [value for value in item if isinstance(value, dict)]
        elif isinstance(item, dict):
            values = [value for field in ('llm_reranked_apis', 'recommended_apis', 'reranked_apis', 'apis') for value in item.get(field) or [] if isinstance(value, dict)]
        for rank, value in enumerate(values, start=1):
            value.setdefault('rank', rank)
        result[instance_id] = values
    return result

def load_target_docs(path: str | Path) -> Dict[str, str]:
    """Return instance_id -> docstring text. Never reads patch/test_patch fields."""
    raw = load_json_or_jsonl(path)
    records = raw['results'] if isinstance(raw, dict) and isinstance(raw.get('results'), list) else raw
    result: Dict[str, str] = {}
    for item in records if isinstance(records, list) else []:
        if not isinstance(item, dict):
            continue
        instance_id = str(item.get('instance_id', '') or '')
        if not instance_id:
            continue
        brief = str(item.get('docstring_brief', '') or '')
        detail = str(item.get('docstring_detail', '') or '')
        text = detail if detail else brief
        if text.strip():
            result[instance_id] = text
    return result

def load_target_metadata(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load only safe target-location metadata; patch fields are never copied."""
    raw = load_json_or_jsonl(path)
    records = raw['results'] if isinstance(raw, dict) and isinstance(raw.get('results'), list) else raw
    allowed = ('repo', 'version', 'file_path', 'func_name', 'start_line', 'end_line', 'dependency_level')
    result: Dict[str, Dict[str, Any]] = {}
    for item in records if isinstance(records, list) else []:
        if not isinstance(item, dict):
            continue
        instance_id = str(item.get('instance_id', '') or '')
        if not instance_id:
            continue
        result[instance_id] = {key: item.get(key) for key in allowed if item.get(key) is not None and str(item.get(key)) != ''}
    return result

def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)

def atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(''.join((json.dumps(item, ensure_ascii=False) + '\n' for item in records)), encoding='utf-8')
    os.replace(temporary, path)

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
