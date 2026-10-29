# 根据API调用频率，获取高频API库

import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Any

class InstanceAPIFrequencyAnalyzer:
    """实例内部API频率分析器 """
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.instance_stats = {}
    
    def analyze_single_instance(self, instance_file: str) -> Dict:
        """分析单个实例文件"""
        instance_id = instance_file.replace('.json', '')
        file_path = os.path.join(self.data_dir, instance_file)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 统计API频率
            api_counter = Counter()
            total_functions = len(data)
            
            for func_data in data:
                apis = func_data.get('source_code_apis', [])
                for api in apis:
                    api_id = api.get('api_id')
                    if api_id:
                        api_counter[api_id] += 1
            
            # 计算频率分布
            freq_1 = sum(1 for freq in api_counter.values() if freq == 1)
            freq_2 = sum(1 for freq in api_counter.values() if freq == 2)
            freq_3 = sum(1 for freq in api_counter.values() if freq == 3)
            freq_ge5 = sum(1 for freq in api_counter.values() if freq >= 5)
            freq_ge8 = sum(1 for freq in api_counter.values() if freq >= 8)
            
            # 收集API完整信息
            api_full_info = []
            api_id_to_info = {}  # 用于去重，保留每个API的完整信息
            
            for func_data in data:
                apis = func_data.get('source_code_apis', [])
                for api in apis:
                    api_id = api.get('api_id')
                    if api_id and api_id not in api_id_to_info:
                        api_id_to_info[api_id] = api
            
            # 按频率排序准备输出
            for api_id, freq in api_counter.most_common():
                if api_id in api_id_to_info:
                    api_info = api_id_to_info[api_id].copy()
                    api_info['frequency'] = freq
                    api_full_info.append(api_info)
            
            # 构建结果
            result = {
                "instance_id": instance_id,
                "total_functions": total_functions,
                "total_api_calls": sum(api_counter.values()),
                "unique_apis": len(api_counter),
                "frequency_distribution": {
                    "frequency_1": freq_1,
                    "frequency_2": freq_2,
                    "frequency_3": freq_3,
                    "frequency_ge5": freq_ge5,
                    "frequency_ge8": freq_ge8
                },
                "apis_with_frequency": api_full_info  
            } 
            enable_min_frequency_filter = True
            min_api_frequency = 2
            if enable_min_frequency_filter and isinstance(min_api_frequency, int) and min_api_frequency > 1:
                filtered_apis = []
                filtered_freqs = []
                for api in result.get('apis_with_frequency', []) or []:
                    if not isinstance(api, dict):
                        continue
                    freq = api.get('frequency')
                    if not isinstance(freq, int):
                        continue
                    if freq < min_api_frequency:
                        continue
                    filtered_apis.append(api)
                    filtered_freqs.append(freq)

                result['apis_with_frequency'] = filtered_apis
                result['unique_apis'] = len(filtered_apis)
                result['total_api_calls'] = sum(filtered_freqs)
                result['frequency_distribution'] = {
                    'frequency_1': sum(1 for f in filtered_freqs if f == 1),
                    'frequency_2': sum(1 for f in filtered_freqs if f == 2),
                    'frequency_3': sum(1 for f in filtered_freqs if f == 3),
                    'frequency_ge5': sum(1 for f in filtered_freqs if f >= 5),
                    'frequency_ge8': sum(1 for f in filtered_freqs if f >= 8),
                }
            
            self.instance_stats[instance_id] = result
            return result
            
        except Exception as e:
            print(f"处理文件 {instance_file} 时出错: {e}")
            return None
    
    def analyze_all_instances(self):
        """分析所有实例"""
        json_files = [f for f in os.listdir(self.data_dir) if f.endswith('.json') and f != 'summary.json']
        
        print(f"找到 {len(json_files)} 个实例文件")
        
        for i, filename in enumerate(json_files, 1):
            if i % 20 == 0:
                print(f"正在处理第 {i}/{len(json_files)} 个文件...")
            
            result = self.analyze_single_instance(filename)
            
        
        print(f"\n分析完成! 总共处理了 {len(self.instance_stats)} 个实例")
        return self.instance_stats
    
    
    def save_all_results(self, output_dir: str):
        """保存所有实例的结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n保存所有实例的结果到: {output_dir}")
        
        for instance_id, stats in self.instance_stats.items():
            output_file = os.path.join(output_dir, f"{instance_id}_api_freq.json")
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
    
        
        print(f"已保存 {len(self.instance_stats)} 个实例的API频率文件")
    

def main():
    """主函数"""
    # 配置路径
    data_dir = "/.../get_train_dataset_HF_internal_imports"
    output_dir = "/.../instance_source_code_apis_ast_lib_high_freq"
    
    print("开始分析实例内部API频率分布...")
    print(f"数据目录: {data_dir}")
    print(f"输出目录: {output_dir}")
    
    # 创建分析器
    analyzer = InstanceAPIFrequencyAnalyzer(data_dir)
    
    
    analyzer.analyze_all_instances()
    
    analyzer.save_all_results(output_dir)
    
    print(f"\n所有任务完成!")
    
    return analyzer



if __name__ == "__main__":
    analyzer = main()
    