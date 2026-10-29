# 用于获取实例对应的完整API库

import os
import subprocess
import json
from typing import Dict, List, Any, Tuple
import ast

# 数据集路径
DATASET_PATH = "/home/.../HumanEvo/HumanEvo/HumanEvo_Python.json"

# 结果保存目录-每个实例对应的完整API库
RESULT_DIR = "/home/.../instances_source_code_apis_ast_lib"
os.makedirs(RESULT_DIR, exist_ok=True)  # 确保结果目录存在


def git_reset_to_commit(repo_path: str, commit_hash: str) -> bool:
    """将项目回滚到指定的base_commit版本"""
    if not os.path.exists(os.path.join(repo_path, ".git")):
        print(f"错误：{repo_path} 不是Git仓库")
        return False

    try:
        original_dir = os.getcwd()
        os.chdir(repo_path)
        
        # 检查commit是否存在
        check_result = subprocess.run(
            ["git", "cat-file", "-e", f"{commit_hash}^{{commit}}"],
            capture_output=True,
            text=True
        )
        if check_result.returncode != 0:
            print(f"错误：commit {commit_hash} 不存在")
            os.chdir(original_dir)
            return False

        # 执行回滚操作
        print(f"正在将项目回滚到 commit: {commit_hash}")
        subprocess.run(
            ["git", "reset", "--hard", commit_hash],
            check=True,
            capture_output=True,
            text=True
        )
        subprocess.run(
            ["git", "clean", "-fd"],  # 清理未跟踪文件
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


def is_core_code(file_path: str, repo_root: str, repo_name: str = "") -> bool:
    """判断文件是否为核心代码（非测试、非文档）"""
    # 只处理Python文件
    if not file_path.endswith(".py"):
        return False
    
    # 相对路径分析
    rel_path = os.path.relpath(file_path, repo_root)
    path_parts = rel_path.lower().split(os.sep)
    
    # 如果是pytest-dev/pytest项目，不过滤测试目录
    if "pytest-dev/pytest" in repo_name:
        # 对于pytest项目，不过滤测试目录
        pass
    else:
        # 其他项目正常排除测试目录
        if any(pattern in path_parts for pattern in TEST_DIR_PATTERNS):
            return False
    
    # 排除文档目录
    if any(pattern in path_parts for pattern in DOC_DIR_PATTERNS):
        return False
    
    # 排除指定忽略文件
    if os.path.basename(file_path) in IGNORE_FILES:
        return False
    
    return True

def get_package_path(file_path: str, repo_root: str) -> str:
    """
    获取文件对应的包路径
    
    Args:
        file_path: 文件的绝对路径
        repo_root: 项目根目录
        
    Returns:
        包路径，例如 "django.db.models.enums"
    """
    # 获取相对于项目根目录的路径
    rel_path = os.path.relpath(file_path, repo_root)
    
    # 移除文件扩展名
    rel_path = rel_path.replace('.py', '')
    
    # 处理 __init__.py 文件
    if rel_path.endswith('__init__'):
        rel_path = rel_path[:-9]  # 移除最后的 '__init__'
    
    # 将路径分隔符替换为点
    package_path = rel_path.replace(os.sep, '.')
    
    # 移除开头的点（如果有）
    if package_path.startswith('.'):
        package_path = package_path[1:]
    
    return package_path

def extract_class_base_classes(class_node: ast.ClassDef) -> List[str]:
    """
    提取类的基类（父类）信息
    
    Args:
        class_node: 类定义的AST节点
        
    Returns:
        基类名称列表
    """
    base_classes = []
    
    for base in class_node.bases:
        if isinstance(base, ast.Name):
            base_classes.append(base.id)
        elif isinstance(base, ast.Attribute):
            # 处理形如 module.ClassName 的基类
            base_classes.append(ast.unparse(base))
        elif isinstance(base, ast.Subscript):
            # 处理泛型基类，如 Generic[T]
            base_classes.append(ast.unparse(base))
    
    return base_classes

def get_parent_classes(class_name: str, class_info: Dict) -> List[str]:
    """
    递归获取类的所有间接父类（不包括直接父类）
    
    Args:
        class_name: 类名
        class_info: 类信息字典
        
    Returns:
        间接父类列表，按照继承层级排列
    """
    if class_name not in class_info:
        return []
    
    indirect_parents = []
    direct_parents = class_info[class_name]['base_classes']
    
    # 递归获取每个直接父类的所有父类（包括直接父类的直接父类和间接父类）
    for parent in direct_parents:
        # 获取父类的所有父类（包括直接和间接）
        all_parents_of_parent = get_parent_classes(parent, class_info)
        # 同时也要包括父类本身的直接父类
        if parent in class_info:
            all_parents_of_parent.extend(class_info[parent]['base_classes'])
        
        # 去重并添加到结果中
        for ancestor in all_parents_of_parent:
            if ancestor not in indirect_parents and ancestor not in direct_parents:
                indirect_parents.append(ancestor)
    
    return list(set(indirect_parents))  # 最终去重
def extract_function_signature(func_node: ast.FunctionDef) -> str:
    """提取函数签名"""
    args = []
    defaults_start = len(func_node.args.args) - len(func_node.args.defaults)
    
    for i, arg in enumerate(func_node.args.args):
        arg_str = arg.arg
        if i >= defaults_start:
            default_idx = i - defaults_start
            default_val = ast.unparse(func_node.args.defaults[default_idx])
            arg_str += f" = {default_val}"
        args.append(arg_str)
    
    # 处理 *args
    if func_node.args.vararg:
        args.append(f"*{func_node.args.vararg.arg}")
    
    # 处理 **kwargs
    if func_node.args.kwarg:
        args.append(f"**{func_node.args.kwarg.arg}")
    
    # 处理返回类型注解
    return_annotation = ""
    if func_node.returns:
        return_annotation = f" -> {ast.unparse(func_node.returns)}"
    
    return f"def {func_node.name}({', '.join(args)}){return_annotation}"


def extract_class_function_signature(class_name: str, method_node: ast.FunctionDef) -> str:
    """提取类方法签名"""
    args = []
    defaults_start = len(method_node.args.args) - len(method_node.args.defaults)
    
    for i, arg in enumerate(method_node.args.args):
        arg_str = arg.arg
        if i >= defaults_start:
            default_idx = i - defaults_start
            default_val = ast.unparse(method_node.args.defaults[default_idx])
            arg_str += f" = {default_val}"
        args.append(arg_str)
    
    # 处理 *args
    if method_node.args.vararg:
        args.append(f"*{method_node.args.vararg.arg}")
    
    # 处理 **kwargs
    if method_node.args.kwarg:
        args.append(f"**{method_node.args.kwarg.arg}")
    
    # 处理返回类型注解
    return_annotation = ""
    if method_node.returns:
        return_annotation = f" -> {ast.unparse(method_node.returns)}"
    
    return f"{class_name}.{method_node.name}({', '.join(args)}){return_annotation}"


def extract_class_variable_signature(class_name: str, var_name: str) -> str:
    """提取类变量签名"""
    return f"{class_name}.{var_name}"


def get_docstring(node) -> str:
    """获取节点的文档字符串"""
    if ast.get_docstring(node):
        return ast.get_docstring(node)
    return ""

def extract_instance_variables_from_all_sources(class_node: ast.ClassDef, class_name: str) -> List[Tuple[str, ast.AST]]:
    """
    从类的所有可能位置提取实例变量
    
    Args:
        class_node: 类定义的AST节点
        class_name: 类名
        
    Returns:
        实例变量的(签名, 节点)列表
    """
    instance_vars = {}
    
    for item in class_node.body:
        # 1. __init__ 方法中的实例变量
        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
            vars_in_method = extract_instance_variables_from_method(item, class_name)
            for sig, node in vars_in_method:
                if sig not in instance_vars:
                    instance_vars[sig] = node
        
        # 2. __new__ 方法中的实例变量
        elif isinstance(item, ast.FunctionDef) and item.name == "__new__":
            vars_in_method = extract_instance_variables_from_new_method(item, class_name)
            for sig, node in vars_in_method:
                if sig not in instance_vars:
                    instance_vars[sig] = node
    
    return list(instance_vars.items())

def extract_instance_variables_from_method(method_node: ast.FunctionDef, class_name: str) -> List[Tuple[str, ast.AST]]:
    """
    从init方法中提取实例变量
    
    Args:
        method_node: 方法AST节点
        class_name: 类名
        
    Returns:
        实例变量(签名, 节点)列表
    """
    instance_vars = []
    
    for node in ast.walk(method_node):
        # 查找形如 self.var = value 的赋值语句
        if isinstance(node, ast.Assign):
            for target in node.targets:
                # 检查是否是属性赋值，如 self.var
                if isinstance(target, ast.Attribute):
                    # 检查属性所属的对象是否是self
                    if (isinstance(target.value, ast.Name) and 
                        target.value.id == 'self'):
                        var_name = target.attr
                        signature = extract_class_variable_signature(class_name, var_name)
                        instance_vars.append((signature, node))
        
        # 查找形如 self.var: type 的类型注解
        elif isinstance(node, ast.AnnAssign):
            if (isinstance(node.target, ast.Attribute) and
                isinstance(node.target.value, ast.Name) and
                node.target.value.id == 'self'):
                var_name = node.target.attr
                signature = extract_class_variable_signature(class_name, var_name)
                instance_vars.append((signature, node))
    
    return instance_vars

def extract_instance_variables_from_new_method(new_node: ast.FunctionDef, class_name: str) -> List[Tuple[str, ast.AST]]:
    """
    从 __new__ 方法中提取实例变量
    
    Args:
        new_node: __new__ 方法AST节点
        class_name: 类名
        
    Returns:
        实例变量(签名, 节点)列表
    """
    instance_vars = []
    
    for node in ast.walk(new_node):
        # 查找形如 instance.var = value 的赋值语句
        if isinstance(node, ast.Assign):
            for target in node.targets:
                # 检查是否是属性赋值，如 instance.var
                if isinstance(target, ast.Attribute):
                    # 检查属性所属的对象是否是实例变量
                    if (isinstance(target.value, ast.Name) and 
                        target.value.id in ['instance', 'obj', 'self', 'cls']):
                        var_name = target.attr
                        signature = extract_class_variable_signature(class_name, var_name)
                        instance_vars.append((signature, node))
        
        # 查找形如 instance.var: type 的类型注解
        elif isinstance(node, ast.AnnAssign):
            if (isinstance(node.target, ast.Attribute) and
                isinstance(node.target.value, ast.Name) and
                node.target.value.id in ['instance', 'obj', 'self', 'cls']):
                var_name = node.target.attr
                signature = extract_class_variable_signature(class_name, var_name)
                instance_vars.append((signature, node))
    
    return instance_vars

def get_source_code_from_file(file_path: str, node: ast.AST) -> str:
    """
    从文件中获取节点的完整源代码
    
    Args:
        file_path: 源文件路径
        node: AST节点
        
    Returns:
        节点的完整源代码
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source_lines = f.readlines()
        
        # 获取节点的行号（从1开始）
        if hasattr(node, 'lineno'):
            start_line = node.lineno - 1  # 转换为0-based索引
            # 获取结束行号，如果有end_lineno则使用，否则使用start_line
            if hasattr(node, 'end_lineno') and node.end_lineno:
                end_line = node.end_lineno  # end_lineno是1-based的，所以不需要减1
            else:
                # 如果没有end_lineno，只取一行
                end_line = start_line + 1
            
            # 提取源代码行
            source_code = ''.join(source_lines[start_line:end_line])
            return source_code.strip()
        else:
            return ""
    except Exception as e:
        print(f"获取源代码失败: {e}")
        return ""

def get_class_variable_source_code(file_path: str, class_node: ast.ClassDef, var_name: str) -> str:
    """
    获取类变量定义的那一行源代码
    
    Args:
        file_path: 源文件路径
        class_node: 类定义的AST节点
        var_name: 变量名
        
    Returns:
        类变量定义行的源代码
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source_lines = f.readlines()
        
        # 遍历类体中的节点，找到定义该变量的节点
        for item in class_node.body:
            # 处理赋值语句
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name) and target.id == var_name:
                        # 找到定义变量的行
                        start_line = item.lineno - 1
                        if hasattr(item, 'end_lineno') and item.end_lineno:
                            end_line = item.end_lineno
                        else:
                            end_line = start_line + 1
                        return ''.join(source_lines[start_line:end_line]).strip()
            
            # 处理类型注解
            elif isinstance(item, ast.AnnAssign):
                if isinstance(item.target, ast.Name) and item.target.id == var_name:
                    start_line = item.lineno - 1
                    if hasattr(item, 'end_lineno') and item.end_lineno:
                        end_line = item.end_lineno
                    else:
                        end_line = start_line + 1
                    return ''.join(source_lines[start_line:end_line]).strip()
        
        return ""
    except Exception as e:
        print(f"获取类变量源代码失败: {e}")
        return ""
def extract_apis_from_ast(tree: ast.AST, file_path: str, repo_root: str) -> List[Dict[str, str]]:
    """
    从AST中提取API信息
    
    这个函数通过分析Python源代码的抽象语法树(AST)，提取出所有API定义，
    包括普通函数、类方法、类变量和实例变量，并记录它们的包路径和继承关系。
    
    Args:
        tree: Python源代码的AST树
        file_path: 源文件的绝对路径
        repo_root: 项目根目录的路径
        
    Returns:
        包含API信息的字典列表，每个字典代表一个API定义
    """
    apis = []  # 存储所有提取的API信息
    processed_nodes = set()  # 记录已处理的节点ID，避免重复处理
    seen_signatures = set()  # 记录已看到的API签名，避免重复提取
    
    # 获取包路径：将文件路径转换为包名格式（如 django.db.models）
    package_path = get_package_path(file_path, repo_root)
    
    # 存储类信息，用于后续查找父类
    class_info = {}
    
    # ========== 第一遍遍历：收集所有类的基本信息 ==========
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):  # 处理类定义节点
            class_name = node.name
            # 提取类的直接基类
            base_classes = extract_class_base_classes(node)
            class_info[class_name] = {
                'base_classes': base_classes,  # 直接父类列表
                'node': node  # 类定义的AST节点
            }
    
    # ========== 第二遍遍历：提取API信息 ==========
    for node in ast.walk(tree):
        node_id = id(node)  # 获取节点的唯一ID
        if node_id in processed_nodes:
            continue  # 如果节点已处理过，跳过
            
        # ========== 处理函数定义节点 ==========
        if isinstance(node, ast.FunctionDef):
            processed_nodes.add(node_id)  # 标记为已处理
            
            # 检查是否是嵌套函数（在另一个函数内部定义的函数）
            parent = getattr(node, 'parent', None)
            is_nested_function = False
            
            # 递归检查父节点，确定是否是嵌套函数
            current_parent = parent
            while current_parent:
                if isinstance(current_parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_nested_function = True
                    break
                current_parent = getattr(current_parent, 'parent', None)
            
            # 如果是嵌套函数，跳过不处理（我们只处理顶级函数和类方法）
            if is_nested_function:
                continue
                
            # ========== 提取普通函数 ==========
            if not hasattr(node, 'parent') or not isinstance(node.parent, ast.ClassDef):
                    # 普通函数：不在任何类中定义的函数
                    signature = extract_function_signature(node)
                    # 检查是否已存在相同签名
                    if signature not in seen_signatures:
                        seen_signatures.add(signature)
                        docstring = get_docstring(node)
                        # 获取函数的完整源代码
                        source_code = get_source_code_from_file(file_path, node)
                        apis.append({
                            "api_single_function_signature": signature,  # 函数签名
                            "api_single_function_docstring": docstring,  # 文档字符串
                            "api_single_function_package": package_path,  # 包路径
                            "api_single_function_source_code": source_code,  # 函数完整源代码
                            "file_path": file_path  # 源文件路径
                        })
            else:
                # ========== 类方法 ==========
                signature = extract_class_function_signature(node.parent.name, node)
                # 检查是否已存在相同签名
                if signature not in seen_signatures:
                    seen_signatures.add(signature)
                    docstring = get_docstring(node)
                    # 获取方法的完整源代码
                    source_code = get_source_code_from_file(file_path, node)
                    
                    # 获取父类信息
                    direct_parents = class_info[node.parent.name]['base_classes']  # 直接父类
                    indirect_parents = get_parent_classes(node.parent.name, class_info)  # 间接父类
                    
                    api_data = {
                        "api_class_function_signature": signature,  # 方法签名
                        "api_class_function_docstring": docstring,   # 文档字符串
                        "api_class_function_belong_class": node.parent.name,  # 所属类名
                        "api_class_function_package": package_path,  # 包路径
                        "api_class_function_source_code": source_code,  # 方法完整源代码
                        "file_path": file_path  # 源文件路径
                    }
                    
                    # 添加直接父类信息
                    if direct_parents:
                        api_data["api_class_function_direct_parents"] = direct_parents
                    
                    # 添加间接父类信息
                    if indirect_parents:
                        api_data["api_class_function_indirect_parents"] = indirect_parents
                    
                    apis.append(api_data)
        
        # ========== 处理类定义节点 ==========
        elif isinstance(node, ast.ClassDef):
            processed_nodes.add(node_id)  # 标记为已处理
            # 检查是否是空类（只有pass）
            if is_empty_class(node):
                # 为空类生成默认的__init__方法
                class_signature = f"{node.name} pass"
                if class_signature not in seen_signatures:
                    seen_signatures.add(class_signature)
                    
                    # 获取父类信息
                    direct_parents = class_info[node.name]['base_classes']  # 直接父类
                    indirect_parents = get_parent_classes(node.name, class_info)  # 间接父类
                    # 获取类的完整源代码
                    class_source_code = get_source_code_from_file(file_path, node)
                    api_data = {
                        "api_class_function_signature": class_signature,  # 方法签名
                        "api_class_function_docstring": "",   # 空文档字符串
                        "api_class_function_belong_class": node.name,  # 所属类名
                        "api_class_function_package": package_path,  # 包路径
                        "api_class_function_source_code": class_source_code,  # 类完整源代码
                        "file_path": file_path  # 源文件路径
                    }
                    
                    # 添加直接父类信息
                    if direct_parents:
                        api_data["api_class_function_direct_parents"] = direct_parents
                    
                    # 添加间接父类信息
                    if indirect_parents:
                        api_data["api_class_function_indirect_parents"] = indirect_parents
                    
                    apis.append(api_data)
                    continue  # 跳过空类的其他处理
            # 从类的所有可能位置提取实例变量（__init__和__new__方法）
            all_instance_vars = extract_instance_variables_from_all_sources(node, node.name)
            for var_signature, var_node in all_instance_vars:
                if var_signature not in seen_signatures:
                    seen_signatures.add(var_signature)
                    
                    # 获取父类信息
                    direct_parents = class_info[node.name]['base_classes']  # 直接父类
                    indirect_parents = get_parent_classes(node.name, class_info)  # 间接父类
                    
                    # 获取变量定义的源代码
                    var_source_code = get_source_code_from_file(file_path, var_node)

                    api_data = {
                        "api_class_variable_signature": var_signature,  # 变量签名
                        "api_class_variable_docstring": "",  # 实例变量通常没有文档字符串
                        "api_class_variable_belong_class": node.name,  # 所属类名
                        "api_class_variable_package": package_path,  # 包路径
                        "api_class_variable_source_code": var_source_code, # 变量源代码
                        "file_path": file_path  # 源文件路径
                    }
                    
                    # 添加直接父类信息
                    if direct_parents:
                        api_data["api_class_variable_direct_parents"] = direct_parents
                    
                    # 添加间接父类信息
                    if indirect_parents:
                        api_data["api_class_variable_indirect_parents"] = indirect_parents
                    
                    apis.append(api_data)
            
            # 提取类中的方法和类变量
            for item in node.body:
                # ========== 处理类方法 ==========
                if isinstance(item, ast.FunctionDef):
                    signature = extract_class_function_signature(node.name, item)
                    # 检查是否已存在相同签名
                    if signature not in seen_signatures:
                        seen_signatures.add(signature)
                        docstring = get_docstring(item)
                        # 获取方法的完整源代码
                        source_code = get_source_code_from_file(file_path, item)
                        # 获取父类信息
                        direct_parents = class_info[node.name]['base_classes']  # 直接父类
                        indirect_parents = get_parent_classes(node.name, class_info)  # 间接父类
                        
                        api_data = {
                            "api_class_function_signature": signature,  # 方法签名
                            "api_class_function_docstring": docstring,   # 文档字符串
                            "api_class_function_belong_class": node.name,  # 所属类名
                            "api_class_function_package": package_path,  # 包路径
                            "api_class_function_source_code": source_code,  # 方法完整源代码
                            "file_path": file_path  # 源文件路径
                        }
                        
                        # 添加直接父类信息
                        if direct_parents:
                            api_data["api_class_function_direct_parents"] = direct_parents
                        
                        # 添加间接父类信息
                        if indirect_parents:
                            api_data["api_class_function_indirect_parents"] = indirect_parents
                        
                        apis.append(api_data)
                
                # ========== 处理类变量 ==========
                elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                    # 类变量（静态类变量）：在类体中直接定义的变量
                    if isinstance(item, ast.Assign):
                        for target in item.targets:
                            if isinstance(target, ast.Name):
                                var_name = target.id
                                signature = extract_class_variable_signature(node.name, var_name)
                                # 检查是否已存在相同签名
                                if signature not in seen_signatures:
                                    seen_signatures.add(signature)
                                    
                                    # 获取父类信息
                                    direct_parents = class_info[node.name]['base_classes']  # 直接父类
                                    indirect_parents = get_parent_classes(node.name, class_info)  # 间接父类
                                    
                                    # 获取变量定义的源代码
                                    var_source_code = get_source_code_from_file(file_path, item)

                                    api_data = {
                                        "api_class_variable_signature": signature,  # 变量签名
                                        "api_class_variable_docstring": "",  # 类变量通常没有文档字符串
                                        "api_class_variable_belong_class": node.name,  # 所属类名
                                        "api_class_variable_package": package_path,  # 包路径
                                        "api_class_variable_source_code": var_source_code, # 变量源代码
                                        "file_path": file_path  # 源文件路径
                                    }
                                    
                                    # 添加直接父类信息
                                    if direct_parents:
                                        api_data["api_class_variable_direct_parents"] = direct_parents
                                    
                                    # 添加间接父类信息
                                    if indirect_parents:
                                        api_data["api_class_variable_indirect_parents"] = indirect_parents
                                    
                                    apis.append(api_data)
                    elif isinstance(item, ast.AnnAssign):
                        if isinstance(item.target, ast.Name):
                            var_name = item.target.id
                            signature = extract_class_variable_signature(node.name, var_name)
                            # 检查是否已存在相同签名
                            if signature not in seen_signatures:
                                seen_signatures.add(signature)
                                
                                # 获取父类信息
                                direct_parents = class_info[node.name]['base_classes']  # 直接父类
                                indirect_parents = get_parent_classes(node.name, class_info)  # 间接父类
                                
                                # 获取变量定义的源代码
                                var_source_code = get_source_code_from_file(file_path, item)

                                api_data = {
                                    "api_class_variable_signature": signature,  # 变量签名
                                    "api_class_variable_docstring": "",  # 类变量通常没有文档字符串
                                    "api_class_variable_belong_class": node.name,  # 所属类名
                                    "api_class_variable_package": package_path,  # 包路径
                                    "api_class_variable_source_code": var_source_code, # 变量源代码
                                    "file_path": file_path  # 源文件路径
                                }
                                
                                # 添加直接父类信息（如果有）
                                if direct_parents:
                                    api_data["api_class_variable_direct_parents"] = direct_parents
                                
                                # 添加间接父类信息（如果有）
                                if indirect_parents:
                                    api_data["api_class_variable_indirect_parents"] = indirect_parents
                                
                                apis.append(api_data)
    
    return apis


def process_python_file(file_path: str, repo_root: str) -> List[Dict[str, str]]:
    """处理单个Python文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        # 为AST节点添加parent引用
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                child.parent = node
        
        apis = extract_apis_from_ast(tree, file_path, repo_root)
        return apis
    except SyntaxError as e:
        print(f"语法错误，跳过文件 {file_path}: {e}")
        return []
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")
        return []


def save_file_result_to_instance_json(instance_info: Dict[str, str], file_apis: List[Dict[str, str]]) -> None:
    """实时保存API结果"""
    instance_id = instance_info["instance_id"]
    output_path = os.path.join(RESULT_DIR, f"{instance_id}_source_code_apis.json")
    
    # 读取已有结果或创建新结果
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                instance_result = json.load(f)
        except Exception as e:
            # print(f"读取已有结果失败，重新初始化：{e}")
            instance_result = {
                "instance_id": instance_id,
                "repo": instance_info["repo"],
                "base_commit": instance_info["base_commit"],
                "version": instance_info["version"],
                "source_apis": []
            }
    else:
        instance_result = {
            "instance_id": instance_id,
            "repo": instance_info["repo"],
            "base_commit": instance_info["base_commit"],
            "version": instance_info["version"],
            "source_apis": []
        }
    
    # 重写整个API列表，而不是追加
    instance_result["source_apis"] = file_apis
    
    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(instance_result, f, ensure_ascii=False, indent=2)
    
    print(f"已保存 {len(file_apis)} 个API到 {output_path}")

def is_empty_class(class_node: ast.ClassDef) -> bool:
    """
    检查类是否为空（只有pass、文档字符串或省略号）
    """
    if not class_node.body:
        return True
    
    for item in class_node.body:
        if isinstance(item, ast.Pass):
            continue
        elif isinstance(item, ast.Expr):
            # 检查是否是文档字符串（字符串常量）
            if (isinstance(item.value, ast.Constant) and 
                isinstance(item.value.value, str)):
                continue
            # 检查是否是省略号 (...)
            elif (isinstance(item.value, ast.Constant) and 
                  item.value.value is Ellipsis):
                continue
        # 如果有任何其他类型的节点，就不是空类
        return False
    
    return True
def traverse_and_process_project(repo_path: str, instance_info: Dict[str, str]) -> None:
    """遍历项目并处理所有核心Python文件"""
    total_apis = 0
    repo_name = instance_info.get("repo", "")
    all_apis = []  # 收集所有API
    
    for root, dirs, files in os.walk(repo_path):
        # 如果是pytest项目，不排除测试目录；其他项目排除测试目录
        if "pytest-dev/pytest" not in repo_name:
            dirs[:] = [d for d in dirs if not any(pattern in d.lower() for pattern in TEST_DIR_PATTERNS)]
        dirs[:] = [d for d in dirs if not any(pattern in d.lower() for pattern in DOC_DIR_PATTERNS)]
        for file in files:
            file_path = os.path.join(root, file)
            if is_core_code(file_path, repo_path, repo_name):
                file_apis = process_python_file(file_path, repo_path)
                all_apis.extend(file_apis)  # 累积API
                total_apis += len(file_apis)
    
    # 一次性保存所有API
    save_file_result_to_instance_json(instance_info, all_apis)
    
    print(f"\n该实例所有核心文件处理完成！共提取 {total_apis} 个非空API")

def process_single_instance(instance: Dict[str, str]) -> None:
    """处理单个数据实例"""
    instance_info = {
        "instance_id": instance.get("instance_id"),
        "repo": instance.get("repo", ""),
        "base_commit": instance.get("base_commit"),
        "version": instance.get("version", ""),
    }
    instance_id = instance_info["instance_id"]
    
    if not all([instance_id, instance_info["repo"], instance_info["base_commit"]]):
        print(f"跳过不完整实例: {instance_id}")
        return
    
    repo_dir_name = instance_info["repo"].replace("/", "__")
    project_path = os.path.join(
        "/home/.../HumanEvo/evaluation/testbed",
        f"{repo_dir_name}__{instance_info['version']}"
    )
    
    if not os.path.exists(project_path):
        print(f"项目路径不存在: {project_path}")
        return
    
    if not git_reset_to_commit(project_path, instance_info["base_commit"]):
        print(f"实例 {instance_id} 处理失败（回滚失败）")
        return
    
    print(f"\n开始提取 {project_path} 的核心API")
    traverse_and_process_project(project_path, instance_info)
    
    output_path = os.path.join(RESULT_DIR, f"{instance_id}_source_code_apis.json")
    print(f"\n实例 {instance_id} 全量处理完成！最终结果：{output_path}\n")


def main() -> None:
    """主函数"""
    try:
        print(f"加载数据集: {DATASET_PATH}")
        with open(DATASET_PATH, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        for i, instance in enumerate(dataset, 1):
            print(f"\n===== 开始处理第 {i}/{len(dataset)} 个实例 =====")
            process_single_instance(instance)
    
    except Exception as e:
        print(f"主程序错误: {str(e)}")


if __name__ == "__main__":
    # 定义常量
    TEST_DIR_PATTERNS = ["test", "tests", "testing"]  # 测试目录关键词
    DOC_DIR_PATTERNS = ["doc", "docs", "documentation"]  # 文档目录关键词
    IGNORE_FILES = ["setup.py", "conftest.py"]  # 忽略的非核心文件
    
    main()



