import argparse
import json
import os
from collections import Counter
from typing import Dict

class InstanceAPIFrequencyAnalyzer:
    """实例内部API频率分析器 """
    
    def __init__(self, data_dir: str, min_api_frequency: int = 2):
        self.data_dir = data_dir
        self.min_api_frequency = min_api_frequency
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
                "apis_with_frequency": api_full_info  # 所有API
            }
 
            enable_min_frequency_filter = self.min_api_frequency > 1
            min_api_frequency = self.min_api_frequency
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
            
            if result:
                # 打印该实例的频率分布
                self._print_instance_summary(result)
        
        print(f"\n分析完成! 总共处理了 {len(self.instance_stats)} 个实例")
        return self.instance_stats
    
    def _print_instance_summary(self, stats: Dict):
        """打印单个实例的简要总结"""
        instance_id = stats['instance_id']
        dist = stats['frequency_distribution']
        
        print(f"{instance_id:30s} | 函数: {stats['total_functions']:4d} | "
              f"API: {stats['unique_apis']:4d} | "
              f"=1: {dist['frequency_1']:4d} | "
              f"=2: {dist['frequency_2']:4d} | "
              f"=3: {dist['frequency_3']:4d} | "
              f"≥5: {dist['frequency_ge5']:4d} | "
              f"≥8: {dist['frequency_ge8']:4d}")
    
    def save_all_results(self, output_dir: str):
        """保存所有实例的结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n💾 保存所有实例的结果到: {output_dir}")
        
        for instance_id, stats in self.instance_stats.items():
            output_file = os.path.join(output_dir, f"{instance_id}_api_freq.json")
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
        
        # 保存汇总统计
        self._save_summary_report(output_dir)
        
        print(f"已保存 {len(self.instance_stats)} 个实例的API频率文件")
    
    def _save_summary_report(self, output_dir: str):
        """保存汇总报告"""
        summary = {
            "total_instances": len(self.instance_stats),
            "instances": []
        }
        
        for instance_id, stats in self.instance_stats.items():
            instance_summary = {
                "instance_id": instance_id,
                "total_functions": stats["total_functions"],
                "unique_apis": stats["unique_apis"],
                "total_api_calls": stats["total_api_calls"],
                **stats["frequency_distribution"]
            }
            summary["instances"].append(instance_summary)
        
        # 计算平均值
        if self.instance_stats:
            summary["averages"] = {
                "avg_functions": sum(s["total_functions"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_unique_apis": sum(s["unique_apis"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_api_calls": sum(s["total_api_calls"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_frequency_1": sum(s["frequency_1"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_frequency_2": sum(s["frequency_2"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_frequency_3": sum(s["frequency_3"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_frequency_ge5": sum(s["frequency_ge5"] for s in summary["instances"]) / len(self.instance_stats),
                "avg_frequency_ge8": sum(s["frequency_ge8"] for s in summary["instances"]) / len(self.instance_stats)
            }
        
        summary_file = os.path.join(output_dir, "summary_api_frequency.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"汇总报告已保存: {summary_file}")
    
    def print_overall_statistics(self):
        """打印总体统计信息"""
        if not self.instance_stats:
            print("没有分析数据")
            return
        
        print("\n" + "="*120)
        print("总体统计信息")
        print("="*120)
        
        # 表头
        print(f"{'统计项':<30} {'总计':<12} {'平均值':<12} {'最小值':<12} {'最大值':<12}")
        print("-" * 120)
        
        stats_to_show = [
            ("函数数量", "total_functions"),
            ("唯一API数量", "unique_apis"),
            ("API调用总次数", "total_api_calls"),
            ("频率=1的API", "frequency_1"),
            ("频率=2的API", "frequency_2"),
            ("频率=3的API", "frequency_3"),
            ("频率≥5的API", "frequency_ge5"),
            ("频率≥8的API", "frequency_ge8")
        ]
        
        for name, key in stats_to_show:
            if key in ["total_functions", "unique_apis", "total_api_calls"]:
                values = [stats[key] for stats in self.instance_stats.values()]
            else:
                values = [stats["frequency_distribution"][key] for stats in self.instance_stats.values()]
            
            total = sum(values)
            avg = total / len(values)
            min_val = min(values)
            max_val = max(values)
            
            print(f"{name:<30} {total:<12} {avg:<12.2f} {min_val:<12} {max_val:<12}")
        
        print("="*120)
def _load_json_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _write_json_file(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _ensure_frequency_distribution(stats):
    if not isinstance(stats, dict):
        return {
            'frequency_1': 0,
            'frequency_2': 0,
            'frequency_3': 0,
            'frequency_ge5': 0,
            'frequency_ge8': 0,
        }
    dist = stats.get('frequency_distribution')
    if not isinstance(dist, dict):
        dist = {}
        stats['frequency_distribution'] = dist
    dist.setdefault('frequency_1', 0)
    dist.setdefault('frequency_2', 0)
    dist.setdefault('frequency_3', 0)
    dist.setdefault('frequency_ge5', 0)
    dist.setdefault('frequency_ge8', 0)
    return dist


def _ensure_int_field(stats, key):
    if not isinstance(stats, dict):
        return
    val = stats.get(key)
    if not isinstance(val, int):
        stats[key] = 0


def _normalize_label_api_for_append(label_api):
    if not isinstance(label_api, dict):
        return None
    api_id = label_api.get('api_id')
    if not api_id:
        return None
    payload = dict(label_api)
    payload['api_id'] = api_id
    payload['frequency'] = 1
    return payload


def sync_labeled_apis_into_instance_high_freq(
    annotation_with_ids_path,
    instance_high_freq_dir,
    dry_run=False,
):
    annotations = _load_json_file(annotation_with_ids_path)
    if not isinstance(annotations, list):
        print(f"ERROR: annotation file is not a list: {annotation_with_ids_path}")
        return

    total_label_apis = 0
    hit_label_apis = 0
    total_added = 0
    missing_instance_files = 0

    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        instance_id = ann.get('instance_id')
        matched_apis = ann.get('matched_apis') or []
        if not instance_id or not isinstance(matched_apis, list) or not matched_apis:
            continue

        instance_file = os.path.join(instance_high_freq_dir, f"{instance_id}_api_freq.json")
        if not os.path.exists(instance_file):
            missing_instance_files += 1
            continue

        stats = _load_json_file(instance_file)
        if not isinstance(stats, dict):
            continue

        apis_with_frequency = stats.get('apis_with_frequency')
        if not isinstance(apis_with_frequency, list):
            apis_with_frequency = []
            stats['apis_with_frequency'] = apis_with_frequency

        existing_ids = set()
        for item in apis_with_frequency:
            if isinstance(item, dict) and item.get('api_id'):
                existing_ids.add(item['api_id'])

        dist = _ensure_frequency_distribution(stats)
        _ensure_int_field(stats, 'unique_apis')
        _ensure_int_field(stats, 'total_api_calls')

        added_this_instance = 0
        label_ids_seen = set()
        for label_api in matched_apis:
            if not isinstance(label_api, dict):
                continue
            api_id = label_api.get('api_id')
            if not api_id:
                continue

            if api_id in label_ids_seen:
                continue
            label_ids_seen.add(api_id)

            total_label_apis += 1
            if api_id in existing_ids:
                hit_label_apis += 1
                continue

            payload = _normalize_label_api_for_append(label_api)
            if payload is None:
                continue

            apis_with_frequency.append(payload)
            existing_ids.add(api_id)

            stats['unique_apis'] += 1
            stats['total_api_calls'] += 1
            dist['frequency_1'] += 1
            added_this_instance += 1
            total_added += 1

        if added_this_instance > 0 and not dry_run:
            _write_json_file(instance_file, stats)

    ratio = (hit_label_apis / total_label_apis) if total_label_apis else 0.0
    print("=" * 80)
    print(f"label_api_hit_ratio: {hit_label_apis}/{total_label_apis} ({ratio * 100:.2f}%)")
    print(f"added_missing_label_apis: {total_added}")
    print(f"missing_instance_api_freq_files: {missing_instance_files}")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(description="Build per-instance high-frequency Java API libraries")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--annotation-with-ids")
    parser.add_argument("--dry-run-label-sync", action="store_true")
    args = parser.parse_args()
    if args.min_frequency < 1:
        parser.error("--min-frequency must be positive")

    analyzer = InstanceAPIFrequencyAnalyzer(args.input_dir, args.min_frequency)
    analyzer.analyze_all_instances()
    analyzer.print_overall_statistics()
    analyzer.save_all_results(args.output_dir)
    if args.annotation_with_ids:
        sync_labeled_apis_into_instance_high_freq(
            annotation_with_ids_path=args.annotation_with_ids,
            instance_high_freq_dir=args.output_dir,
            dry_run=args.dry_run_label_sync,
        )


if __name__ == "__main__":
    main()
