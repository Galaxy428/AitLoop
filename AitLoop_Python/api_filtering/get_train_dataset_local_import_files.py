# 用于根据导入重叠过滤出核心文件并完成函数调用关系分析
import json
import os
import subprocess
import re
import ast
import hashlib
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any

class CodeAnalyzer:
    def __init__(self, base_path, api_lib_path):
        self.base_path = base_path
        self.api_lib_path = api_lib_path

    def checkout_commit(self, repo_path, commit_sha):
        if not os.path.exists(os.path.join(repo_path, ".git")):
            print(f"错误：{repo_path} 不是Git仓库")
            return False

        try:
            original_dir = os.getcwd()
            os.chdir(repo_path)

            check_result = subprocess.run(
                ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
                capture_output=True,
                text=True
            )
            if check_result.returncode != 0:
                print(f"错误：commit {commit_sha} 不存在")
                os.chdir(original_dir)
                return False

            print(f"正在将项目回滚到 commit: {commit_sha}")
            subprocess.run(
                ["git", "reset", "--hard", commit_sha],
                check=True,
                capture_output=True,
                text=True
            )
            subprocess.run(
                ["git", "clean", "-fd"],
                check=True,
                capture_output=True,
                text=True
            )

            os.chdir(original_dir)
            print(f"项目 {repo_path} 回滚成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Git操作失败: {e.stderr}")
            return False
        except Exception as e:
            print(f"回滚失败: {str(e)}")
            return False

    def get_repo_path(self, repo, version):
        repo_dir = repo.replace('/', '__')
        return os.path.join(self.base_path, f"{repo_dir}__{version}")

    def find_function_node(self, file_path, func_name, start_line):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            tree = ast.parse(content)


            if start_line is not None and isinstance(start_line, str):
                try:
                    start_line = int(start_line)
                except ValueError:
                    print(f"无效的起始行号: {start_line}")
                    return None, None

            clean_func_name = func_name
            if func_name.startswith("def "):
                match = re.match(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', func_name)
                if match:
                    clean_func_name = match.group(1)

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if item.lineno == start_line:
                                if item.name == clean_func_name:
                                    return item, node.name
                                else:
                                    print(f"警告: 行号 {start_line} 对应的类方法名是 '{item.name}'，不是预期的 '{clean_func_name}'")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.lineno == start_line:
                        if node.name == clean_func_name:
                            return node, None
                        else:
                            print(f"警告: 行号 {start_line} 对应的函数名是 '{node.name}'，不是预期的 '{clean_func_name}'")


            print(f"未找到起始行号为 {start_line} 且函数名为 '{clean_func_name}' 的函数")
            return None, None

        except Exception as e:
            print(f"解析文件 {file_path} 时出错: {e}")
            return None, None

    def extract_imports(self, file_path: str) -> Dict[str, Any]:
        imports_info = {
            'modules': {},
            'imports_from': {},
            'imports_direct': set(),
            'imports_aliases': {},
        }

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            tree = ast.parse(content)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        module_name = alias.name
                        alias_name = alias.asname if alias.asname else alias.name
                        imports_info['modules'][alias_name] = module_name
                        imports_info['imports_direct'].add(module_name)
                        if alias.asname:
                            imports_info['imports_aliases'][alias.asname] = alias.name

                elif isinstance(node, ast.ImportFrom):
                    module_name = node.module if node.module else ""
                    level = node.level

                    for alias in node.names:
                        symbol_name = alias.name
                        alias_name = alias.asname if alias.asname else alias.name

                        if level > 0:
                            full_module_path = module_name
                        else:
                            full_module_path = module_name

                        if full_module_path not in imports_info['imports_from']:
                            imports_info['imports_from'][full_module_path] = {}

                        imports_info['imports_from'][full_module_path][alias_name] = symbol_name
                        imports_info['imports_aliases'][alias_name] = symbol_name
            return imports_info


        except Exception as e:
            print(f"提取导入信息时出错: {e}")
            return imports_info

    def collect_context_scope(self, current_class: str, file_path: str, imports_info: Dict, api_library: List[Dict]) -> Dict[str, Set[Tuple[str, str]]]:
        context_scope = {
            'classes': set(),
            'functions': set()
        }

        if current_class:
            current_class_info = self._find_class_by_name_and_file(current_class, file_path, api_library)
            if current_class_info:
                package = self._get_class_package(current_class_info)
                context_scope['classes'].add((current_class, package))

        if current_class:
            parent_classes = self._get_all_parent_classes(current_class, file_path, imports_info, api_library)
            context_scope['classes'].update(parent_classes)

        file_classes = self._find_classes_in_file(file_path, api_library)
        context_scope['classes'].update(file_classes)

        imported_classes = self._find_imported_classes(imports_info, api_library)
        context_scope['classes'].update(imported_classes)

        file_functions = self._find_functions_in_file(file_path, api_library)
        context_scope['functions'].update(file_functions)

        imported_functions = self._find_imported_functions(imports_info, api_library)
        context_scope['functions'].update(imported_functions)

        return context_scope

    def _get_all_parent_classes(self, current_class: str, file_path: str, imports_info: Dict, api_library: List[Dict]) -> Set[Tuple[str, str]]:
        parent_classes = set()
        visited = set()

        def _recursive_get_parents(class_name: str, package: str):
            if (class_name, package) in visited:
                return
            visited.add((class_name, package))

            class_info = self._find_class_by_name_and_package(class_name, package, api_library)
            if not class_info:
                return

            direct_parents = []
            if 'api_class_function_direct_parents' in class_info:
                direct_parents.extend(class_info['api_class_function_direct_parents'])
            if 'api_class_variable_direct_parents' in class_info:
                direct_parents.extend(class_info['api_class_variable_direct_parents'])

            for parent_class in direct_parents:
                parent_candidates = self._find_classes_by_name_with_package_filter(
                    parent_class, package, imports_info, api_library
                )

                for parent_info in parent_candidates:
                    parent_package = self._get_class_package(parent_info)
                    parent_classes.add((parent_class, parent_package))

                    _recursive_get_parents(parent_class, parent_package)

        current_class_info = self._find_class_by_name_and_file(current_class, file_path, api_library)
        if current_class_info:
            current_package = self._get_class_package(current_class_info)
            _recursive_get_parents(current_class, current_package)

        return parent_classes

    def extract_called_apis(self, func_node, file_path: str, context_scope: Dict) -> List[Dict[str, Any]]:
        apis = []
        processed_attributes = set()

        possible_class_names = {class_name for class_name, _ in context_scope['classes']}

        for node in ast.walk(func_node):
            if node in processed_attributes:
                continue

            api_info = {}

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id

                    if func_name in possible_class_names and func_name and func_name[0].isupper():
                        api_info = {
                            'type': 'class_constructor_call',
                            'class_name': func_name,
                            'line': node.lineno,
                            'context': 'class_constructor'
                        }
                    else:
                        api_info = {
                            'type': 'function_call',
                            'name': func_name,
                            'line': node.lineno,
                            'context': 'direct'
                        }

                elif isinstance(node.func, ast.Attribute):
                    processed_attributes.add(node.func)

                    if (isinstance(node.func.value, ast.Call) and 
                        isinstance(node.func.value.func, ast.Name) and 
                        node.func.value.func.id == 'super'):

                        method_name = node.func.attr

                        api_info = {
                            'type': 'super_call',
                            'method': method_name,
                            'line': node.lineno,
                            'context': 'super'
                        }

                    elif isinstance(node.func.value, ast.Name):
                        obj_name = node.func.value.id
                        method_name = node.func.attr

                        if obj_name == 'self':
                            api_info = {
                                'type': 'self_call',
                                'method': method_name,
                                'line': node.lineno,
                                'context': 'self'
                            }
                        elif obj_name == 'super':
                            api_info = {
                                'type': 'super_call',
                                'method': method_name,
                                'line': node.lineno,
                                'context': 'super'
                            }
                        elif obj_name in possible_class_names and obj_name and obj_name[0].isupper():
                            api_info = {
                                'type': 'class_call',
                                'class_name': obj_name,
                                'method': method_name,
                                'line': node.lineno,
                                'context': 'class_method'
                            }
                        else:
                            api_info = {
                                'type': 'instance_call',
                                'instance': obj_name,
                                'method': method_name,
                                'line': node.lineno,
                                'context': 'instance_method'
                            }

                    elif isinstance(node.func.value, ast.Attribute):
                        processed_attributes.add(node.func)

                        full_path = self._get_full_attribute_path(node.func)
                        parts = full_path.split('.')

                        if parts[0] == 'self':
                            if len(parts) == 2:
                                api_info = {
                                    'type': 'self_call',
                                    'method': parts[1],
                                    'line': node.lineno,
                                    'context': 'self'
                                }
                            elif len(parts) > 2:
                                attr_api_info = {
                                    'type': 'self_attribute',
                                    'attribute': '.'.join(parts[1:-1]),
                                    'line': node.lineno,
                                    'context': 'self_attribute'
                                }
                                apis.append(attr_api_info)

                                api_info = {
                                    'type': 'self_call',
                                    'method': parts[-1],
                                    'line': node.lineno,
                                    'context': 'self_nested'
                                }
                        else:
                            if len(parts) == 2:
                                if parts[0] in possible_class_names and parts[0] and parts[0][0].isupper():
                                    api_info = {
                                        'type': 'class_call',
                                        'class_name': parts[0],
                                        'method': parts[1],
                                        'line': node.lineno,
                                        'context': 'class_method'
                                    }
                                else:
                                    api_info = {
                                        'type': 'instance_call',
                                        'instance': parts[0],
                                        'method': parts[1],
                                        'line': node.lineno,
                                        'context': 'instance_method'
                                    }
                            elif len(parts) > 2:
                                api_info = {
                                    'type': 'nested_call',
                                    'object': '.'.join(parts[:-1]),
                                    'method': parts[-1],
                                    'line': node.lineno,
                                    'context': 'nested_attribute'
                                }

            elif isinstance(node, ast.Attribute):
                if node not in processed_attributes:
                    if (isinstance(node.value, ast.Call) and 
                        isinstance(node.value.func, ast.Name) and 
                        node.value.func.id == 'super'):

                        api_info = {
                            'type': 'super_call',
                            'method': node.attr,
                            'line': node.lineno,
                            'context': 'super_attribute'
                        }

                    elif isinstance(node.value, ast.Name):
                        obj_name = node.value.id
                        attr_name = node.attr

                        if obj_name == 'self':
                            api_info = {
                                'type': 'self_attribute',
                                'attribute': attr_name,
                                'line': node.lineno,
                                'context': 'self_attribute'
                            }
                        else:
                            api_info = {
                                'type': 'attribute_access',
                                'object': obj_name,
                                'attribute': attr_name,
                                'line': node.lineno,
                                'context': 'attribute'
                            }

            elif isinstance(node, ast.Name):
                name = node.id

                if name in possible_class_names and name and name[0].isupper():
                    api_info = {
                        'type': 'class_reference',
                        'class_name': name,
                        'line': node.lineno,
                        'context': 'class_reference'
                    }

            if api_info:
                apis.append(api_info)

        return apis
    def match_apis_in_scope(self, called_apis: List[Dict], context_scope: Dict, api_library: List[Dict], 
                          current_class: str, file_path: str, imports_info: Dict) -> List[Dict]:
        matched_apis = []

        for api_call in called_apis:
            candidates = []

            if api_call['type'] in ['self_call', 'self_attribute']:
                candidates = self._match_self_call(api_call, current_class, file_path, api_library, context_scope)

            elif api_call['type'] == 'super_call':
                candidates = self._match_super_call(api_call, current_class, file_path, imports_info, api_library, context_scope)

            elif api_call['type'] == 'class_constructor_call':
                candidates = self._match_class_constructor_call(api_call, context_scope, api_library)

            elif api_call['type'] == 'class_call':
                candidates = self._match_class_call(api_call, context_scope, api_library)

            elif api_call['type'] == 'function_call':
                candidates = self._match_function_call(api_call, context_scope, api_library)

            elif api_call['type'] == 'class_reference':
                candidates = self._match_class_reference(api_call, context_scope, api_library)

            elif api_call['type'] in ['instance_call', 'nested_call', 'attribute_access']:
                candidates = self._match_general_call(api_call, context_scope, api_library)

            for candidate in candidates:
                if candidate not in matched_apis:
                    matched_apis.append(candidate)

        return matched_apis
    def _match_class_reference(self, api_call: Dict, context_scope: Dict, api_library: List[Dict]) -> List[Dict]:
        class_name = api_call.get('class_name')
        if not class_name:
            return []


        for ctx_class, ctx_package in context_scope['classes']:
            if ctx_class == class_name:
                candidates = self._find_any_class_member(class_name, ctx_package, api_library)
                if candidates:
                    return candidates

        return []
    def _match_self_call(self, api_call: Dict, current_class: str, file_path: str, 
                        api_library: List[Dict], context_scope: Dict) -> List[Dict]:
        method_name = api_call.get('method') or api_call.get('attribute')
        if not method_name or not current_class:
            return []


        current_class_candidates = self._find_in_class(method_name, current_class, file_path, api_library)
        if current_class_candidates:
            return current_class_candidates

        parent_candidates = self._find_in_parent_classes(method_name, current_class, file_path, api_library, context_scope)
        if parent_candidates:
            return parent_candidates

        return []

    def _match_super_call(self, api_call: Dict, current_class: str, file_path: str, 
                         imports_info: Dict, api_library: List[Dict], context_scope: Dict) -> List[Dict]:
        method_name = api_call.get('method')
        if not method_name or not current_class:
            return []


        direct_parents = self._get_direct_parents(current_class, file_path, api_library)

        for parent_class, parent_package in direct_parents:
            candidates = self._find_in_class_by_package(method_name, parent_class, parent_package, api_library)
            if candidates:
                return candidates

        for class_name, package in context_scope['classes']:
            if class_name != current_class and (class_name, package) not in direct_parents:
                candidates = self._find_in_class_by_package(method_name, class_name, package, api_library)
                if candidates:
                    return candidates

        return []

    def _match_class_constructor_call(self, api_call: Dict, context_scope: Dict, api_library: List[Dict]) -> List[Dict]:
        class_name = api_call.get('class_name')
        if not class_name:
            return []


        for ctx_class, ctx_package in context_scope['classes']:
            if ctx_class == class_name:
                candidates = self._find_any_class_member(class_name, ctx_package, api_library)
                if candidates:
                    return candidates

        return []

    def _match_class_call(self, api_call: Dict, context_scope: Dict, api_library: List[Dict]) -> List[Dict]:
        class_name = api_call.get('class_name')
        method_name = api_call.get('method')
        if not class_name or not method_name:
            return []


        for ctx_class, ctx_package in context_scope['classes']:
            if ctx_class == class_name:
                candidates = self._find_in_class_by_package(method_name, class_name, ctx_package, api_library)
                if candidates:
                    return candidates

        return []

    def _match_function_call(self, api_call: Dict, context_scope: Dict, api_library: List[Dict]) -> List[Dict]:
        func_name = api_call.get('name')
        if not func_name:
            return []


        for func, package in context_scope['functions']:
            if func == func_name:
                candidates = self._find_function_by_package(func_name, package, api_library)
                if candidates:
                    return candidates

        return []

    def _match_general_call(self, api_call: Dict, context_scope: Dict, api_library: List[Dict]) -> List[Dict]:
        method_name = api_call.get('method') or api_call.get('attribute')
        if not method_name:
            return []


        candidates = []
        for class_name, package in context_scope['classes']:
            class_candidates = self._find_in_class_by_package(method_name, class_name, package, api_library)
            candidates.extend(class_candidates)

        for func_name, package in context_scope['functions']:
            if func_name == method_name:
                func_candidates = self._find_function_by_package(func_name, package, api_library)
                candidates.extend(func_candidates)

        return candidates

    def _find_in_class(self, method_name: str, class_name: str, file_path: str, api_library: List[Dict]) -> List[Dict]:
        candidates = []
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                if self._extract_method_name(api_def) == method_name:
                    if self._is_same_file(api_def.get('file_path', ''), file_path):
                        candidates.append(api_def)
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                if self._extract_variable_name(api_def) == method_name:
                    if self._is_same_file(api_def.get('file_path', ''), file_path):
                        candidates.append(api_def)
        return candidates

    def _find_in_class_by_package(self, method_name: str, class_name: str, package: str, api_library: List[Dict]) -> List[Dict]:
        candidates = []
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                if self._extract_method_name(api_def) == method_name:
                    api_package = self._get_class_package(api_def)
                    if self._is_package_match(api_package, package):
                        candidates.append(api_def)
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                if self._extract_variable_name(api_def) == method_name:
                    api_package = self._get_class_package(api_def)
                    if self._is_package_match(api_package, package):
                        candidates.append(api_def)
        return candidates

    def _find_in_parent_classes(self, method_name: str, current_class: str, file_path: str, 
                               api_library: List[Dict], context_scope: Dict) -> List[Dict]:
        visited = set()

        def _recursive_find(class_name: str, package: str):
            if (class_name, package) in visited:
                return []
            visited.add((class_name, package))

            candidates = self._find_in_class_by_package(method_name, class_name, package, api_library)
            if candidates:
                return candidates

            class_info = self._find_class_by_name_and_package(class_name, package, api_library)
            if class_info:
                direct_parents = []
                if 'api_class_function_direct_parents' in class_info:
                    direct_parents.extend(class_info['api_class_function_direct_parents'])
                if 'api_class_variable_direct_parents' in class_info:
                    direct_parents.extend(class_info['api_class_variable_direct_parents'])

                for parent_class in direct_parents:
                    for ctx_class, ctx_package in context_scope['classes']:
                        if ctx_class == parent_class:
                            result = _recursive_find(parent_class, ctx_package)
                            if result:
                                return result

            return []

        current_class_info = self._find_class_by_name_and_file(current_class, file_path, api_library)
        if current_class_info:
            current_package = self._get_class_package(current_class_info)
            return _recursive_find(current_class, current_package)

        return []

    def _get_direct_parents(self, class_name: str, file_path: str, api_library: List[Dict]) -> List[Tuple[str, str]]:
        direct_parents = []
        class_info = self._find_class_by_name_and_file(class_name, file_path, api_library)
        if class_info:
            if 'api_class_function_direct_parents' in class_info:
                for parent in class_info['api_class_function_direct_parents']:
                    parent_info = self._find_class_by_name(parent, api_library)
                    if parent_info:
                        package = self._get_class_package(parent_info)
                        direct_parents.append((parent, package))
            if 'api_class_variable_direct_parents' in class_info:
                for parent in class_info['api_class_variable_direct_parents']:
                    parent_info = self._find_class_by_name(parent, api_library)
                    if parent_info:
                        package = self._get_class_package(parent_info)
                        direct_parents.append((parent, package))
        return direct_parents

    def _find_any_class_member(self, class_name: str, package: str, api_library: List[Dict]) -> List[Dict]:
        candidates = []

        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    candidates.append(api_def)
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    candidates.append(api_def)

        if candidates:
            init_candidates = [c for c in candidates if 'api_class_function_belong_class' in c and 
                            self._extract_method_name(c) == '__init__']
            if init_candidates:
                return [init_candidates[0]]

            special_methods = [c for c in candidates if 'api_class_function_belong_class' in c and 
                            self._extract_method_name(c).startswith('__') and 
                            self._extract_method_name(c).endswith('__')]
            if special_methods:
                return [special_methods[0]]

            method_candidates = [c for c in candidates if 'api_class_function_belong_class' in c]
            if method_candidates:
                return [method_candidates[0]]

            variable_candidates = [c for c in candidates if 'api_class_variable_belong_class' in c]
            if variable_candidates:
                return [variable_candidates[0]]

            return [candidates[0]]

        return []

    def _is_package_match(self, api_package: str, target_package: str) -> bool:
        if not api_package or not target_package:
            return False

        if api_package == target_package:
            return True

        if api_package.endswith('.' + target_package):
            return True

        if target_package.endswith('.' + api_package):
            return True

        if api_package.startswith(target_package + '.'):
            return True

        api_parts = api_package.split('.')
        target_parts = target_package.split('.')

        min_len = min(len(api_parts), len(target_parts))
        for i in range(min_len):
            if api_parts[:i+1] == target_parts[:i+1]:
                return True

        for i in range(1, min_len + 1):
            if api_parts[-i:] == target_parts[-i:]:
                return True

        return False

    def _find_function_by_package(self, func_name: str, package: str, api_library: List[Dict]) -> List[Dict]:
        candidates = []
        for api_def in api_library:
            if 'api_single_function_signature' in api_def:
                signature = api_def['api_single_function_signature']
                extracted_name = self._extract_function_name(signature)

                if extracted_name == func_name:
                    api_package = api_def.get('api_single_function_package', '')
                    if self._is_package_match(api_package, package):
                        candidates.append(api_def)
        return candidates

    def _get_full_attribute_path(self, node):
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_full_attribute_path(node.value)}.{node.attr}"
        return ""

    def _find_class_by_name_and_file(self, class_name: str, file_path: str, api_library: List[Dict]) -> Optional[Dict]:
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                if self._is_same_file(api_def.get('file_path', ''), file_path):
                    return api_def
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                if self._is_same_file(api_def.get('file_path', ''), file_path):
                    return api_def
        return None

    def _find_class_by_name_and_package(self, class_name: str, package: str, api_library: List[Dict]) -> Optional[Dict]:
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    return api_def
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    return api_def
        return None

    def _find_class_by_name(self, class_name: str, api_library: List[Dict]) -> Optional[Dict]:
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                return api_def
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                return api_def
        return None

    def _find_classes_in_file(self, file_path: str, api_library: List[Dict]) -> Set[Tuple[str, str]]:
        file_classes = set()
        for api_def in api_library:
            api_file_path = api_def.get('file_path', '')
            if not self._is_same_file(api_file_path, file_path):
                continue
            if 'api_class_function_belong_class' in api_def:
                class_name = api_def['api_class_function_belong_class']
                package = self._get_class_package(api_def)
                file_classes.add((class_name, package))
            elif 'api_class_variable_belong_class' in api_def:
                class_name = api_def['api_class_variable_belong_class']
                package = self._get_class_package(api_def)
                file_classes.add((class_name, package))
        return file_classes

    def _find_functions_in_file(self, file_path: str, api_library: List[Dict]) -> Set[Tuple[str, str]]:
        file_functions = set()
        for api_def in api_library:
            api_file_path = api_def.get('file_path', '')
            if not self._is_same_file(api_file_path, file_path):
                continue
            if 'api_single_function_signature' in api_def:
                signature = api_def['api_single_function_signature']
                func_name = self._extract_function_name(signature)
                if func_name:
                    package = api_def.get('api_single_function_package', '')
                    file_functions.add((func_name, package))
        return file_functions

    def _find_imported_classes(self, imports_info: Dict, api_library: List[Dict]) -> Set[Tuple[str, str]]:
        imported_classes = set()

        for module_path, symbols in imports_info['imports_from'].items():
            for alias, original in symbols.items():
                if original and (original[0].isupper() or 
                                (len(original) > 1 and original[0] == '_' and original[1].isupper())):
                    if self._is_class_in_api_library(original, module_path, api_library):
                        imported_classes.add((original, module_path))
                elif original and original[0].islower():
                    if self._is_class_in_api_library(original, module_path, api_library):
                        imported_classes.add((original, module_path))

        return imported_classes

    def _is_class_in_api_library(self, class_name: str, package: str, api_library: List[Dict]) -> bool:
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    return True
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                api_package = self._get_class_package(api_def)
                if self._is_package_match(api_package, package):
                    return True
        return False

    def _find_imported_functions(self, imports_info: Dict, api_library: List[Dict]) -> Set[Tuple[str, str]]:
        imported_functions = set()

        for module_path, symbols in imports_info['imports_from'].items():
            for alias, original in symbols.items():
                if original and (original[0].islower() or original[0] == '_'):
                    if self._is_function_in_api_library(original, module_path, api_library):
                        imported_functions.add((original, module_path))
                elif original and original[0].isupper():
                    if self._is_function_in_api_library(original, module_path, api_library):
                        imported_functions.add((original, module_path))

        return imported_functions
    def _is_function_in_api_library(self, func_name: str, package: str, api_library: List[Dict]) -> bool:
        for api_def in api_library:
            if 'api_single_function_signature' in api_def:
                signature = api_def['api_single_function_signature']
                extracted_name = self._extract_function_name(signature)
                if extracted_name == func_name:
                    api_package = api_def.get('api_single_function_package', '')
                    if self._is_package_match(api_package, package):
                        return True
        return False
    def _find_classes_by_name_with_package_filter(self, class_name: str, current_package: str, 
                                            imports_info: Dict, api_library: List[Dict]) -> List[Dict]:
        candidates = []
        for api_def in api_library:
            if 'api_class_function_belong_class' in api_def and api_def['api_class_function_belong_class'] == class_name:
                candidates.append(api_def)
            elif 'api_class_variable_belong_class' in api_def and api_def['api_class_variable_belong_class'] == class_name:
                candidates.append(api_def)

        if len(candidates) <= 1:
            return candidates

        filtered_candidates = []
        for candidate in candidates:
            candidate_package = self._get_class_package(candidate)
            if self._is_package_match(candidate_package, current_package) or self._is_package_in_imports(candidate_package, imports_info):
                filtered_candidates.append(candidate)

        return filtered_candidates if filtered_candidates else candidates

    def _is_package_in_imports(self, package: str, imports_info: Dict) -> bool:
        for alias, module_path in imports_info['modules'].items():
            if self._is_package_match(package, module_path):
                return True
        for module_path, symbols in imports_info['imports_from'].items():
            if self._is_package_match(package, module_path):
                return True
        return False

    def _get_class_package(self, api_def: Dict) -> str:
        if 'api_single_function_package' in api_def:
            return api_def['api_single_function_package']
        elif 'api_class_function_package' in api_def:
            return api_def['api_class_function_package']
        elif 'api_class_variable_package' in api_def:
            return api_def['api_class_variable_package']
        return ""

    def _is_same_file(self, file_path1: str, file_path2: str) -> bool:
        rel_path1 = self._extract_relative_path(file_path1)
        rel_path2 = self._extract_relative_path(file_path2)
        return rel_path1 == rel_path2

    def _extract_relative_path(self, full_path: str) -> str:
        patterns = [
            r'.*?/testbed/[^/]+__[^/]+/(.*)',
            r'.*?/evaluation/[^/]+/(.*)',
            r'.*?/HumanEvo/[^/]+/(.*)'
        ]
        for pattern in patterns:
            match = re.search(pattern, full_path)
            if match:
                return match.group(1)
        return full_path

    def _extract_function_name(self, signature):
        match = re.search(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)', signature)
        return match.group(1) if match else None

    def _extract_method_name(self, api_def: Dict) -> str:
        if 'api_class_function_signature' in api_def:
            signature = api_def['api_class_function_signature']
            if '.' in signature:
                return signature.split('.')[-1].split('(')[0]
        return ""

    def _extract_variable_name(self, api_def: Dict) -> str:
        if 'api_class_variable_signature' in api_def:
            signature = api_def['api_class_variable_signature']
            if '.' in signature:
                return signature.split('.')[-1]
        return ""

    def load_api_library(self, instance_id):
        lib_path = os.path.join(self.api_lib_path, f"{instance_id}_source_code_apis.json")
        if os.path.exists(lib_path):
            with open(lib_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def _remove_duplicate_apis_exact_match(self, apis: List[Dict]) -> List[Dict]:
        seen = []
        unique_apis = []
        for api in apis:
            if api not in seen:
                seen.append(api)
                unique_apis.append(api)
        return unique_apis

class ProjectImportAnalyzer:

    def __init__(self):
        self.import_cache = {}
        self.module_to_file_cache = {}
        self.project_modules = set()
        self.source_roots_cache = {}

    def _get_source_roots(self, repo_path):
        if repo_path in self.source_roots_cache:
            return self.source_roots_cache[repo_path]

        candidates = ['src', 'lib', 'python']
        roots = []
        for d in candidates:
            if os.path.isdir(os.path.join(repo_path, d)):
                roots.append(d)

        self.source_roots_cache[repo_path] = roots
        return roots

    def build_project_module_index(self, repo_path):
        if repo_path in self.module_to_file_cache:
            return self.module_to_file_cache[repo_path]

        print(f"构建项目模块索引: {repo_path}")
        module_map = {}

        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']

            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    rel_path = os.path.relpath(file_path, repo_path)

                    module_name = self._file_path_to_module_name(rel_path, repo_path)
                    if module_name:
                        module_map[module_name] = rel_path

                        parts = module_name.split('.')
                        for i in range(1, len(parts)):
                            parent_module = '.'.join(parts[:i])
                            if parent_module not in module_map:
                                module_map[parent_module] = None

        self.module_to_file_cache[repo_path] = module_map
        self.project_modules = set(module_map.keys())

        print(f"索引构建完成: {len(module_map)} 个模块")
        return module_map

    def _file_path_to_module_name(self, rel_path, repo_path=None):
        if not rel_path:
            return ""

        rel_path = rel_path.replace('\\', '/')

        if repo_path:
            for root in self._get_source_roots(repo_path):
                prefix = root + '/'
                if rel_path.startswith(prefix):
                    rel_path = rel_path[len(prefix):]
                    break

        if rel_path.endswith('.py'):
            rel_path = rel_path[:-3]

        if rel_path == '__init__':
            return ""

        if rel_path.endswith('/__init__'):
            rel_path = rel_path[:-9]

        module_name = rel_path.replace('/', '.')

        if module_name.startswith('.'):
            module_name = module_name[1:]

        return module_name

    def is_project_internal_import(self, module_name, repo_path):
        if not module_name:
            return False

        if repo_path not in self.module_to_file_cache:
            self.build_project_module_index(repo_path)

        if module_name in self.project_modules:
            return True

        parts = module_name.split('.')
        for i in range(1, len(parts)):
            prefix = '.'.join(parts[:i])
            if prefix in self.project_modules:
                return True

        if module_name.startswith('.'):
            return True

        return False

    def extract_project_internal_imports(self, file_path, repo_path):
        cache_key = (file_path, repo_path)
        if cache_key in self.import_cache:
            return self.import_cache[cache_key]

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            tree = ast.parse(content)

            imports = {
                'all_imports': set(),
                'simple_imports': set(),
                'from_imports': set(),
                'import_details': []
            }

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        module_name = alias.name

                        if self.is_project_internal_import(module_name, repo_path):
                            imports['simple_imports'].add(module_name)

                            if alias.asname:
                                import_str = f"import {module_name} as {alias.asname}"
                            else:
                                import_str = f"import {module_name}"

                            imports['all_imports'].add(import_str)
                            imports['import_details'].append({
                                'type': 'import',
                                'module': module_name,
                                'alias': alias.asname,
                                'lineno': node.lineno,
                                'is_internal': True
                            })
                        else:
                            imports['import_details'].append({
                                'type': 'import',
                                'module': module_name,
                                'alias': alias.asname,
                                'lineno': node.lineno,
                                'is_internal': False
                            })

                elif isinstance(node, ast.ImportFrom):
                    module_name = node.module or ""
                    level = getattr(node, 'level', 0)

                    is_internal = self.is_project_internal_import(module_name, repo_path) or level > 0

                    for alias in node.names:
                        if alias.name == '*':
                            import_str = f"from {module_name} import *"
                        else:
                            if alias.asname:
                                import_str = f"from {module_name} import {alias.name} as {alias.asname}"
                            else:
                                import_str = f"from {module_name} import {alias.name}"

                        if is_internal:
                            imports['from_imports'].add(import_str)
                            imports['all_imports'].add(import_str)

                        imports['import_details'].append({
                            'type': 'from_import',
                            'module': module_name,
                            'name': alias.name,
                            'alias': alias.asname,
                            'level': level,
                            'lineno': node.lineno,
                            'is_internal': is_internal
                        })

            self.import_cache[cache_key] = imports
            return imports

        except Exception as e:
            print(f"提取项目内部import时出错 {file_path}: {e}")
            return {'all_imports': set(), 'simple_imports': set(), 'from_imports': set(), 'import_details': []}


class DocstringFunctionAnalyzer:
    def __init__(self, base_path, api_lib_path, cache_dir=None, enable_cache=True):
        self.base_path = base_path
        self.api_lib_path = api_lib_path
        self.analyzer = CodeAnalyzer(base_path, api_lib_path)
        self.import_analyzer = ProjectImportAnalyzer()
        self.file_imports_cache = {}
        self.file_ast_cache = {}
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(__file__), "analysis_cache_json")
        self.enable_cache = enable_cache

    def _is_test_file_path(self, file_path, repo_path):
        try:
            if not file_path:
                return False
            p = Path(file_path)
            parts_lower = {str(part).lower() for part in p.parts}
            if {'test', 'tests', 'testing'} & parts_lower:
                return True

            name = p.name.lower()
            if name == 'conftest.py':
                return True
            if name.startswith('test_') and name.endswith('.py'):
                return True
            if name.endswith('_test.py'):
                return True
            return False
        except Exception:
            return False

    def extract_target_internal_imports(self, instance):
        instance_id = instance['instance_id']
        repo = instance['repo']
        version = instance['version']

        repo_path = self.get_repo_path(repo, version)

        original_file_path = os.path.join(repo_path, instance['file_path'])

        if os.path.exists(original_file_path):
            imports = self.import_analyzer.extract_project_internal_imports(original_file_path, repo_path)

            print(f"实例 {instance_id} 的项目内部import信息:")
            print(f"  内部import数量: {len(imports['all_imports'])}")

            internal_count = sum(1 for d in imports['import_details'] if d.get('is_internal'))
            external_count = len(imports['import_details']) - internal_count
            print(f"  总导入语句: {len(imports['import_details'])} (内部: {internal_count}, 外部: {external_count})")

            for i, imp in enumerate(list(imports['all_imports'])[:10], 1):
                print(f"    {i}. {imp}")
            if len(imports['all_imports']) > 10:
                print(f"    ... 还有 {len(imports['all_imports']) - 10} 个")

            return imports
        else:
            print(f"实例文件不存在: {original_file_path}")
            return {'all_imports': set(), 'simple_imports': set(), 'from_imports': set(), 'import_details': []}

    def find_files_with_similar_internal_imports(self, instance, target_imports, min_overlap=1, return_overlap_counts=False):
        repo = instance['repo']
        version = instance['version']
        repo_path = self.get_repo_path(repo, version)

        target_internal_imports = target_imports.get('all_imports', set())

        if not target_internal_imports:
            print("目标实例没有项目内部import语句")
            return []

        print(f"目标实例有 {len(target_internal_imports)} 个项目内部import语句")
        print(f"最小重叠要求: {min_overlap} 个相同的内部import")

        python_files = []
        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if not self._is_test_file_path(os.path.join(root, d), repo_path)]

            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)

                    if self._is_test_file_path(file_path, repo_path):
                        continue

                    rel_path = os.path.relpath(file_path, repo_path)
                    if rel_path == instance['file_path']:
                        continue

                    python_files.append(file_path)

        print(f"项目中总共有 {len(python_files)} 个非测试Python文件需要检查")

        matching_files = []
        import_details = []

        for i, file_path in enumerate(python_files):
            if i % 100 == 0:
                print(f"已检查 {i}/{len(python_files)} 个文件...")

            file_imports = self.import_analyzer.extract_project_internal_imports(file_path, repo_path)
            file_internal_imports = file_imports.get('all_imports', set())

            overlap = target_internal_imports.intersection(file_internal_imports)

            if len(overlap) >= min_overlap:
                matching_files.append(file_path)

                import_details.append({
                    'file': os.path.relpath(file_path, repo_path),
                    'overlap_count': len(overlap),
                    'overlap_items': list(overlap)[:5],
                    'total_internal_imports': len(file_internal_imports)
                })

        print(f"找到 {len(matching_files)} 个文件有相似的项目内部import")

        if return_overlap_counts:
            return [
                {
                    'file_path': os.path.join(repo_path, d['file']),
                    'file': d['file'],
                    'overlap_count': d.get('overlap_count', 0),
                }
                for d in import_details
            ]

        return matching_files

    def analyze_files_functions(self, files_to_analyze, instance):
        instance_id = instance['instance_id']
        repo = instance['repo']
        version = instance['version']
        base_commit = instance['base_commit']

        repo_path = self.get_repo_path(repo, version)

        new_functions_data = []

        cache_shared_hits = 0
        cache_shared_misses = 0
        cache_l1_hits = 0
        cache_l1_misses = 0

        lib_data = self.analyzer.load_api_library(instance_id)
        if not lib_data or 'source_apis' not in lib_data:
            print(f"未找到原始API库: {instance_id}")
            return new_functions_data

        api_library = lib_data['source_apis']
        api_full_match_index = None
        if self.enable_cache:
            try:
                api_full_match_index = self._build_api_library_full_match_index(api_library)
            except Exception:
                api_full_match_index = None

        for file_path in files_to_analyze:
            rel_path = os.path.relpath(file_path, repo_path)
            print(f"分析文件: {rel_path}")

            content = ""
            tree = None
            imports_info = None
            functions = None
            raw_calls_by_signature = None
            file_hash = ""
            shared_cache_path = ""

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            except Exception as e:
                print(f"读取文件失败 {file_path}: {e}")
                continue

            if self.enable_cache:
                try:
                    file_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
                    shared_cache_path = self._get_shared_cache_path(repo, version, rel_path, file_hash)

                    if os.path.exists(shared_cache_path) and api_full_match_index is not None:
                        cached = self._read_json(shared_cache_path)
                        if isinstance(cached, dict) and isinstance(cached.get('functions'), list):
                            remapped_functions = self._remap_shared_cached_functions(
                                cached.get('functions') or [],
                                instance_id,
                                repo,
                                version,
                                rel_path,
                                api_full_match_index,
                            )
                            if remapped_functions is not None:
                                cache_shared_hits += 1
                                print(f"[CACHE][SHARED HIT] {rel_path} -> {shared_cache_path}")
                                new_functions_data.extend(remapped_functions)
                                continue
                            cache_shared_misses += 1
                    else:
                        cache_shared_misses += 1
                except Exception:
                    cache_shared_misses += 1

            if self.enable_cache and file_hash:
                l1_cache_path = self._get_l1_cache_path(repo, version, rel_path, file_hash)
                if os.path.exists(l1_cache_path):
                    cached = self._read_json(l1_cache_path)
                    cache_l1_hits += 1
                    print(f"[CACHE][L1 HIT] {rel_path} -> {l1_cache_path}")
                    if isinstance(cached, dict):
                        cached_imports = cached.get('imports_info')
                        cached_functions = cached.get('functions')
                        if isinstance(cached_imports, dict):
                            imports_info = cached_imports
                        if isinstance(cached_functions, list):
                            functions = []
                            raw_calls_by_signature = {}
                            for f_info in cached_functions:
                                if not isinstance(f_info, dict):
                                    continue
                                raw_calls_by_signature[f_info.get('function_signature')] = f_info.get('raw_calls', [])
                                functions.append({k: v for k, v in f_info.items() if k != 'raw_calls'})
                else:
                    cache_l1_misses += 1
                    print(f"[CACHE][L1 MISS] {rel_path} -> will parse AST/extract raw_calls and write L1 cache")

            if imports_info is None:
                if file_path not in self.file_imports_cache:
                    imports_info = self.analyzer.extract_imports(file_path)
                    self.file_imports_cache[file_path] = imports_info
                else:
                    imports_info = self.file_imports_cache[file_path]

            if functions is None or raw_calls_by_signature is None:
                try:
                    tree = ast.parse(content)
                except Exception as e:
                    print(f"解析文件AST失败 {file_path}: {e}")
                    continue

                functions = []
                raw_calls_by_signature = {}

                parent_map = {}
                for parent in ast.walk(tree):
                    for child in ast.iter_child_nodes(parent):
                        parent_map[child] = parent

                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        parent = parent_map.get(node)
                        if isinstance(parent, ast.ClassDef):
                            f_info = self._extract_method_info_from_node(node, parent.name, file_path, content)
                        else:
                            f_info = self._extract_function_info_from_node(node, file_path, content)

                        if not f_info:
                            continue

                        raw_calls = self._extract_raw_called_apis(node)
                        raw_calls_by_signature[f_info.get('function_signature')] = raw_calls
                        functions.append(f_info)

                if self.enable_cache and file_hash:
                    l1_cache_path = self._get_l1_cache_path(repo, version, rel_path, file_hash)
                    try:
                        cache_payload = {
                            'repo': repo,
                            'version': version,
                            'rel_path': rel_path,
                            'file_hash': file_hash,
                            'imports_info': imports_info,
                            'functions': [
                                {**f, 'raw_calls': raw_calls_by_signature.get(f.get('function_signature'), [])}
                                for f in functions
                            ],
                        }
                        self._write_json(l1_cache_path, cache_payload)
                    except Exception:
                        pass

            context_scope_cache = {}
            shared_functions_payload = []

            for function_info in functions:
                current_class = function_info.get('class_name')
                scope_key = current_class or ""
                if scope_key not in context_scope_cache:
                    context_scope_cache[scope_key] = self.analyzer.collect_context_scope(current_class, file_path, imports_info, api_library)
                context_scope = context_scope_cache[scope_key]

                raw_calls = raw_calls_by_signature.get(function_info.get('function_signature'), [])
                called_apis = self._normalize_raw_called_apis(raw_calls, context_scope)
                matched_apis = self.analyzer.match_apis_in_scope(
                    called_apis,
                    context_scope,
                    api_library,
                    current_class,
                    file_path,
                    imports_info,
                )

                if matched_apis and len(matched_apis) > 0:
                    print(f"函数 {function_info['function_signature']} 调用了 {len(matched_apis)} 个API")
                    function_data = {
                        "function_signature": function_info['function_signature'],
                        "docstring": function_info['docstring'],
                        "source_code": function_info['source_code'],
                        "file_path": rel_path,
                        "repo": repo,
                        "version": version,
                        "instance_id": instance_id,
                        "source_code_apis": self.analyzer._remove_duplicate_apis_exact_match(matched_apis)
                    }

                    new_functions_data.append(function_data)
                    shared_functions_payload.append(function_data)

            if self.enable_cache and file_hash and shared_cache_path:
                try:
                    self._write_json(shared_cache_path, {
                        'repo': repo,
                        'version': version,
                        'rel_path': rel_path,
                        'file_hash': file_hash,
                        'functions': self._strip_instance_and_api_id_from_functions(shared_functions_payload),
                    })
                except Exception:
                    pass

        print(f"新分析了 {len(files_to_analyze)} 个文件，得到 {len(new_functions_data)} 个函数")
        if self.enable_cache:
            print(
                f"[CACHE][SUMMARY] SHARED_HIT={cache_shared_hits} SHARED_MISS={cache_shared_misses} L1_HIT={cache_l1_hits} L1_MISS={cache_l1_misses} "
                f"(files={len(files_to_analyze)})"
            )

        self.file_imports_cache.clear()
        self.file_ast_cache.clear()

        return new_functions_data

    def _get_repo_key(self, repo: str) -> str:
        return (repo or "").replace('/', '__')

    def _get_l1_cache_path(self, repo: str, version: str, rel_path: str, file_hash: str) -> str:
        repo_key = self._get_repo_key(repo)
        rel_path = self._normalize_rel_path(rel_path)
        return os.path.join(self.cache_dir, 'l1', repo_key, str(version), rel_path, f"{file_hash}.json")

    def _get_l2_cache_path(self, instance_id: str, repo: str, version: str, rel_path: str, file_hash: str) -> str:
        repo_key = self._get_repo_key(repo)
        rel_path = self._normalize_rel_path(rel_path)
        return os.path.join(self.cache_dir, 'l2', str(instance_id), repo_key, str(version), rel_path, f"{file_hash}.json")

    def _get_shared_cache_path(self, repo: str, version: str, rel_path: str, file_hash: str) -> str:
        repo_key = self._get_repo_key(repo)
        rel_path = self._normalize_rel_path(rel_path)
        return os.path.join(self.cache_dir, 'shared', repo_key, str(version), rel_path, f"{file_hash}.json")

    def _read_json(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _write_json(self, path: str, data) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        os.replace(tmp_path, path)

    def _strip_api_id(self, api: Dict) -> Dict:
        if not isinstance(api, dict):
            return {}
        return {k: v for k, v in api.items() if k != 'api_id'}

    def _build_api_library_full_match_index(self, api_library: List[Dict]) -> Dict[str, str]:
        index = {}
        for api in api_library or []:
            if not isinstance(api, dict):
                continue
            api_id = api.get('api_id')
            if not api_id:
                continue
            key = json.dumps(self._strip_api_id(api), sort_keys=True, ensure_ascii=False)
            if key not in index:
                index[key] = api_id
        return index

    def _strip_instance_and_api_id_from_functions(self, functions_payload: List[Dict]) -> List[Dict]:
        stripped_functions = []
        for f in functions_payload or []:
            if not isinstance(f, dict):
                continue
            copied = dict(f)
            if 'instance_id' in copied:
                copied.pop('instance_id', None)
            apis = copied.get('source_code_apis')
            if isinstance(apis, list):
                copied['source_code_apis'] = [self._strip_api_id(a) for a in apis if isinstance(a, dict)]
            stripped_functions.append(copied)
        return stripped_functions

    def _remap_shared_cached_functions(
        self,
        cached_functions: List[Dict],
        instance_id: str,
        repo: str,
        version: str,
        rel_path: str,
        api_full_match_index: Dict[str, str],
    ) -> Optional[List[Dict]]:
        remapped = []
        for f in cached_functions or []:
            if not isinstance(f, dict):
                return None
            copied = dict(f)
            copied['instance_id'] = instance_id
            copied['repo'] = repo
            copied['version'] = version
            copied['file_path'] = rel_path

            apis = copied.get('source_code_apis')
            if apis is None:
                apis = []
            if not isinstance(apis, list):
                return None

            remapped_apis = []
            for api_no_id in apis:
                if not isinstance(api_no_id, dict):
                    return None
                key = json.dumps(self._strip_api_id(api_no_id), sort_keys=True, ensure_ascii=False)
                mapped_id = api_full_match_index.get(key)
                if not mapped_id:
                    return None
                remapped_apis.append({**self._strip_api_id(api_no_id), 'api_id': mapped_id})
            copied['source_code_apis'] = remapped_apis
            remapped.append(copied)
        return remapped

    def _get_full_attribute_path(self, node: ast.AST) -> str:
        parts = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        if not parts:
            return ""
        return '.'.join(reversed(parts))

    def _extract_raw_called_apis(self, func_node):
        raw = []
        processed_attributes = set()

        for node in ast.walk(func_node):
            if node in processed_attributes:
                continue

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    raw.append({'kind': 'call_name', 'name': node.func.id, 'line': node.lineno})
                elif isinstance(node.func, ast.Attribute):
                    processed_attributes.add(node.func)

                    if (
                        isinstance(node.func.value, ast.Call)
                        and isinstance(node.func.value.func, ast.Name)
                        and node.func.value.func.id == 'super'
                    ):
                        raw.append({'kind': 'call_attr_super', 'attr': node.func.attr, 'line': node.lineno})
                    elif isinstance(node.func.value, ast.Name):
                        raw.append({'kind': 'call_attr_name', 'obj': node.func.value.id, 'attr': node.func.attr, 'line': node.lineno})
                    elif isinstance(node.func.value, ast.Attribute):
                        processed_attributes.add(node.func)
                        full_path = self._get_full_attribute_path(node.func)
                        raw.append({'kind': 'call_attr_chain', 'path': full_path, 'line': node.lineno})

            elif isinstance(node, ast.Attribute):
                if node in processed_attributes:
                    continue

                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == 'super'
                ):
                    raw.append({'kind': 'attr_super', 'attr': node.attr, 'line': node.lineno})
                elif isinstance(node.value, ast.Name):
                    raw.append({'kind': 'attr_name', 'obj': node.value.id, 'attr': node.attr, 'line': node.lineno})

            elif isinstance(node, ast.Name):
                raw.append({'kind': 'name', 'name': node.id, 'line': node.lineno})

        return raw

    def _normalize_raw_called_apis(self, raw_calls, context_scope):
        apis = []
        possible_class_names = {class_name for class_name, _ in (context_scope.get('classes') or set())}

        for item in raw_calls or []:
            if not isinstance(item, dict):
                continue

            kind = item.get('kind')
            line = item.get('line')

            if kind == 'call_name':
                func_name = item.get('name')
                if func_name in possible_class_names and func_name and func_name[0].isupper():
                    apis.append({'type': 'class_constructor_call', 'class_name': func_name, 'line': line, 'context': 'class_constructor'})
                else:
                    apis.append({'type': 'function_call', 'name': func_name, 'line': line, 'context': 'direct'})

            elif kind == 'call_attr_super':
                apis.append({'type': 'super_call', 'method': item.get('attr'), 'line': line, 'context': 'super'})

            elif kind == 'call_attr_name':
                obj_name = item.get('obj')
                method_name = item.get('attr')

                if obj_name == 'self':
                    apis.append({'type': 'self_call', 'method': method_name, 'line': line, 'context': 'self'})
                elif obj_name == 'super':
                    apis.append({'type': 'super_call', 'method': method_name, 'line': line, 'context': 'super'})
                elif obj_name in possible_class_names and obj_name and obj_name[0].isupper():
                    apis.append({'type': 'class_call', 'class_name': obj_name, 'method': method_name, 'line': line, 'context': 'class_method'})
                else:
                    apis.append({'type': 'instance_call', 'instance': obj_name, 'method': method_name, 'line': line, 'context': 'instance_method'})

            elif kind == 'call_attr_chain':
                full_path = item.get('path') or ""
                parts = full_path.split('.') if full_path else []

                if parts and parts[0] == 'self':
                    if len(parts) == 2:
                        apis.append({'type': 'self_call', 'method': parts[1], 'line': line, 'context': 'self'})
                    elif len(parts) > 2:
                        apis.append({'type': 'self_attribute', 'attribute': '.'.join(parts[1:-1]), 'line': line, 'context': 'self_attribute'})
                        apis.append({'type': 'self_call', 'method': parts[-1], 'line': line, 'context': 'self_nested'})
                elif parts:
                    if len(parts) == 2:
                        if parts[0] in possible_class_names and parts[0] and parts[0][0].isupper():
                            apis.append({'type': 'class_call', 'class_name': parts[0], 'method': parts[1], 'line': line, 'context': 'class_method'})
                        else:
                            apis.append({'type': 'instance_call', 'instance': parts[0], 'method': parts[1], 'line': line, 'context': 'instance_method'})
                    elif len(parts) > 2:
                        apis.append({'type': 'nested_call', 'object': '.'.join(parts[:-1]), 'method': parts[-1], 'line': line, 'context': 'nested_attribute'})

            elif kind == 'attr_super':
                apis.append({'type': 'super_call', 'method': item.get('attr'), 'line': line, 'context': 'super_attribute'})

            elif kind == 'attr_name':
                obj_name = item.get('obj')
                attr_name = item.get('attr')
                if obj_name == 'self':
                    apis.append({'type': 'self_attribute', 'attribute': attr_name, 'line': line, 'context': 'self_attribute'})
                else:
                    apis.append({'type': 'attribute_access', 'object': obj_name, 'attribute': attr_name, 'line': line, 'context': 'attribute'})

            elif kind == 'name':
                name = item.get('name')
                if name in possible_class_names and name and name[0].isupper():
                    apis.append({'type': 'class_reference', 'class_name': name, 'line': line, 'context': 'class_reference'})

        return apis

    def extract_functions_with_docstrings_from_tree(self, file_path, content, tree):
        functions = []

        try:
            parent_map = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parent_map[child] = parent

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    parent = parent_map.get(node)

                    if isinstance(parent, ast.ClassDef):
                        method_info = self._extract_method_info_from_node(node, parent.name, file_path, content)
                        if method_info:
                            functions.append(method_info)
                    else:
                        function_info = self._extract_function_info_from_node(node, file_path, content)
                        if function_info:
                            functions.append(function_info)

            return functions

        except Exception as e:
            print(f"从AST树提取函数文档字符串时出错 {file_path}: {e}")
            return []

    def _extract_function_info_from_node(self, func_node, file_path, file_content):
        docstring = ast.get_docstring(func_node) or ""

        args = [arg.arg for arg in func_node.args.args]
        signature = f"def {func_node.name}({', '.join(args)})"
        source_code = self._extract_source_code_from_node(func_node, file_content)

        return {
            'function_signature': signature,
            'docstring': docstring,
            'source_code': source_code,
            'file_path': file_path,
            'start_line': func_node.lineno,
            'func_name': func_node.name,
            'is_class_method': False,
            'class_name': None
        }

    def _extract_method_info_from_node(self, method_node, class_name, file_path, file_content):
        docstring = ast.get_docstring(method_node) or ""
        source_code = self._extract_source_code_from_node(method_node, file_content)
        args = [arg.arg for arg in method_node.args.args]
        signature = f"{method_node.name}({', '.join(args)})"

        return {
            'function_signature': f"def {class_name}.{signature}",
            'docstring': docstring,
            'source_code': source_code,
            'file_path': file_path,
            'start_line': method_node.lineno,
            'func_name': method_node.name,
            'is_class_method': True,
            'class_name': class_name
        }

    def _extract_source_code_from_node(self, node, file_content):
        try:
            lines = file_content.split('\n')
            start_line = node.lineno - 1

            if hasattr(node, 'end_lineno') and node.end_lineno:
                end_line = node.end_lineno
            else:
                end_line = self._get_node_end_line(node, file_content)

            source_lines = lines[start_line:end_line]
            return '\n'.join(source_lines)
        except Exception as e:
            print(f"提取源代码时出错: {e}")
            return ""

    def analyze_function_apis(self, function_info, repo, version, base_commit, instance_id, 
                             imports_info, file_path, content, tree, api_library):
        func_name = function_info['func_name']
        start_line = function_info['start_line']
        current_class = function_info.get('class_name')

        func_node, detected_class = self.find_function_node_in_tree(tree, func_name, start_line, file_path)

        if not current_class and detected_class:
            current_class = detected_class
            function_info['class_name'] = current_class

        if not func_node:
            print(f"未找到函数: {func_name} 在行号: {start_line} 文件: {file_path}")
            return []

        context_scope = self.analyzer.collect_context_scope(current_class, file_path, imports_info, api_library)

        called_apis = self.analyzer.extract_called_apis(func_node, file_path, context_scope)
        matched_apis = self.analyzer.match_apis_in_scope(called_apis, context_scope, api_library, 
                                                       current_class, file_path, imports_info)

        return matched_apis

    def find_function_node_in_tree(self, tree, func_name, start_line, file_path):
        try:
            detected_class = None

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.lineno == start_line and node.name == func_name:
                        return node, detected_class

                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if child.lineno == start_line and child.name == func_name:
                                detected_class = node.name
                                return child, detected_class

            return None, None
        except Exception as e:
            print(f"在AST树中查找函数节点时出错 {file_path}: {e}")
            return None, None

    def analyze_instance_with_internal_imports(self, instance, new_output_dir, min_overlap=1):
        instance_id = instance['instance_id']
        repo = instance['repo']
        version = instance['version']
        base_commit = instance['base_commit']
        new_output_path = os.path.join(new_output_dir, f"{instance_id}.json")

        print(f"分析实例: {instance_id}")
        print(f"最小重叠(初始): {min_overlap} 个相同的内部import")
        print("-" * 50)

        repo_path = self.get_repo_path(repo, version)

        if not self.checkout_commit(repo_path, base_commit):
            print(f"回滚到base_commit失败: {base_commit}")
            return []

        target_imports = self.extract_target_internal_imports(instance)

        if not target_imports.get('all_imports'):
            print(f"目标实例没有项目内部import语句，跳过: {instance_id}")
            os.makedirs(os.path.dirname(new_output_path), exist_ok=True)
            with open(new_output_path, 'w', encoding='utf-8') as f:
                json.dump([], f, indent=4, ensure_ascii=False)
            return []

        matching_files = self.find_files_with_similar_internal_imports(
            instance,
            target_imports,
            min_overlap=min_overlap,
        )

        if not matching_files:
            print(f"没有找到有相似内部import的文件，跳过: {instance_id}")
            os.makedirs(os.path.dirname(new_output_path), exist_ok=True)
            with open(new_output_path, 'w', encoding='utf-8') as f:
                json.dump([], f, indent=4, ensure_ascii=False)
            return []

        print(f"找到 {len(matching_files)} 个相关文件需要分析")
        functions_data = self.analyze_files_functions(matching_files, instance)
        os.makedirs(os.path.dirname(new_output_path), exist_ok=True)

        with open(new_output_path, 'w', encoding='utf-8') as f:
            json.dump(functions_data, f, indent=4, ensure_ascii=False)

        print(f"实例 {instance_id} 分析完成，共 {len(functions_data)} 个函数")
        print(f"结果保存到: {new_output_path}")

        return functions_data

    def analyze_instance_target_file_only(self, instance, new_output_dir, write_output=True):
        instance_id = instance['instance_id']
        repo = instance['repo']
        version = instance['version']
        base_commit = instance['base_commit']

        print(f"分析实例(仅目标文件): {instance_id}")
        print("-" * 50)

        repo_path = self.get_repo_path(repo, version)

        if not self.checkout_commit(repo_path, base_commit):
            print(f"回滚到base_commit失败: {base_commit}")
            return []


        target_file_path = os.path.join(repo_path, instance['file_path'])
        if not os.path.exists(target_file_path):
            print(f"目标文件不存在，跳过: {instance['file_path']}")
            if write_output:
                new_output_path = os.path.join(new_output_dir, f"{instance_id}.json")
                os.makedirs(os.path.dirname(new_output_path), exist_ok=True)
                with open(new_output_path, 'w', encoding='utf-8') as f:
                    json.dump([], f, indent=4, ensure_ascii=False)
            return []

        results = self.analyze_files_functions([target_file_path], instance)

        if write_output:
            new_output_path = os.path.join(new_output_dir, f"{instance_id}.json")
            os.makedirs(os.path.dirname(new_output_path), exist_ok=True)
            with open(new_output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

        print(f"实例 {instance_id} 分析完成，共 {len(results)} 个函数")
        if write_output:
            print(f"结果保存到: {new_output_path}")
        return results

    def _normalize_rel_path(self, rel_path):
        if not rel_path:
            return ""
        rel_path = str(rel_path).replace('\\\\', '/')
        rel_path = rel_path.lstrip('/')
        return rel_path

    def extract_functions_with_docstrings(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            tree = ast.parse(content)
            return self.extract_functions_with_docstrings_from_tree(file_path, content, tree)

        except Exception as e:
            print(f"提取函数文档字符串时出错 {file_path}: {e}")
            return []

    def _get_node_end_line(self, node, file_content):
        lines = file_content.split('\n')
        start_line = node.lineno - 1
        node_indent = self._get_line_indent(lines[start_line])

        for i in range(start_line + 1, len(lines)):
            current_indent = self._get_line_indent(lines[i])
            if current_indent <= node_indent and lines[i].strip() != '':
                return i

        return len(lines)

    def _get_line_indent(self, line):
        return len(line) - len(line.lstrip())

    def checkout_commit(self, repo_path, commit_sha):
        return self.analyzer.checkout_commit(repo_path, commit_sha)

    def get_repo_path(self, repo, version):
        return self.analyzer.get_repo_path(repo, version)


def main():
    base_path = "/.../HumanEvo/evaluation/testbed_py_projects"
    api_lib_path = "/.../instances_source_code_apis_ast_lib"
    human_evo_path = "/.../HumanEvo/HumanEvo_Python.json"

    new_output_dir = "/.../get_train_dataset_HF_internal_imports"

    os.makedirs(new_output_dir, exist_ok=True)

    analyzer = DocstringFunctionAnalyzer(base_path, api_lib_path)

    with open(human_evo_path, 'r', encoding='utf-8') as f:
        human_evo_data = json.load(f)

    max_new_instances = 200
    total_instances = len(human_evo_data)
    processed_instances = 0
    total_functions = 0
    failed_instances = []
    newly_analyzed_instances = 0

    print(f"开始处理实例")
    print(f"新分析目录: {new_output_dir}")
    print("=" * 60)

    for i, instance in enumerate(human_evo_data):
        instance_id = instance['instance_id']
        new_output_path = os.path.join(new_output_dir, f"{instance_id}.json")

        if os.path.exists(new_output_path):
            try:
                with open(new_output_path, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                if isinstance(existing_data, list):
                    target_rel_path = analyzer._normalize_rel_path(instance.get('file_path', ''))
                    contains_target_file = any(
                        isinstance(item, dict)
                        and analyzer._normalize_rel_path(item.get('file_path', '')) == target_rel_path
                        for item in existing_data
                    )
                    if not contains_target_file:
                        processed_instances += 1
                        total_functions += len(existing_data)
                        print(f"[{i+1}/{total_instances}] 实例 {instance_id} 已完成 import 重叠分析，跳过... (函数: {len(existing_data)} 个)")
                        continue
            except Exception:
                pass

        if newly_analyzed_instances >= max_new_instances:
            print(f"已完成分析 {newly_analyzed_instances} 个新实例，停止。")
            break

        print(f"[{i+1}/{total_instances}] 正在分析 import 重叠文件: {instance_id}")

        try:
            results = analyzer.analyze_instance_with_internal_imports(
                instance,
                new_output_dir,
                min_overlap=1,
            )

            total_functions += len(results)
            processed_instances += 1
            newly_analyzed_instances += 1

            print(f"[{i+1}/{total_instances}] 实例 {instance_id} 分析完成，共 {len(results)} 个函数")

        except Exception as e:
            print(f"[{i+1}/{total_instances}] 分析实例 {instance_id} 时出错: {e}")
            import traceback
            traceback.print_exc()
            failed_instances.append(instance_id)
            newly_analyzed_instances += 1

    print("=" * 60)
    print("所有实例处理完成!")
    print(f"总共处理 {processed_instances}/{total_instances} 个实例")
    print(f"本次新增分析实例数: {newly_analyzed_instances}")
    print(f"总共得到 {total_functions} 个函数")

    if failed_instances:
        print(f"失败的实例: {failed_instances}")

    summary_path = os.path.join(new_output_dir, "summary.json")
    summary = {
        "total_instances": total_instances,
        "processed_instances": processed_instances,
        "failed_instances": len(failed_instances),
        "failed_instance_ids": failed_instances,
        "total_functions": total_functions,
        "analysis_strategy": "internal_import_overlap",
        "min_overlap": 1,
        "new_output_dir": new_output_dir,
        "instances": []
    }

    for instance in human_evo_data:
        instance_id = instance['instance_id']
        instance_file = os.path.join(new_output_dir, f"{instance_id}.json")

        if os.path.exists(instance_file):
            try:
                with open(instance_file, 'r', encoding='utf-8') as f:
                    instance_data = json.load(f)
                    summary["instances"].append({
                        "instance_id": instance_id,
                        "function_count": len(instance_data),
                        "repo": instance['repo'],
                        "version": instance['version'],
                        "file_path": instance['file_path']
                    })
            except:
                summary["instances"].append({
                    "instance_id": instance_id,
                    "function_count": 0,
                    "repo": instance['repo'],
                    "version": instance['version'],
                    "file_path": instance['file_path'],
                    "error": "无法读取结果文件"
                })

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(f"汇总信息已保存到: {summary_path}")


if __name__ == "__main__":

    main()
