#!/usr/bin/env python3
"""
分析SNLI训练数据
评估训练数据量、格式和预估训练时间
"""

import json
import os
from pathlib import Path
import time

def analyze_snli_training_data():
    """分析SNLI训练数据"""
    print("="*80)
    print("SNLI Training Data Analysis")
    print("="*80)
    
    file_path = Path("data/raw/snli_1.0_train.jsonl")
    
    if not file_path.exists():
        print("Error: snli_1.0_train.jsonl not found")
        return
    
    # 获取文件大小
    file_size = file_path.stat().st_size
    print(f"文件大小: {file_size / (1024*1024):.1f} MB")
    
    # 分析文件内容
    print("\n分析文件内容...")
    
    total_lines = 0
    sample_data = []
    sentence_lengths = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 1000:  # 只分析前1000行来估算
                break
            
            try:
                data = json.loads(line.strip())
                sample_data.append(data)
                
                # 分析句子长度
                if 'sentence1' in data:
                    sentence_lengths.append(len(data['sentence1'].split()))
                if 'sentence2' in data:
                    sentence_lengths.append(len(data['sentence2'].split()))
                    
            except json.JSONDecodeError:
                continue
    
    # 估算总行数
    print("估算总行数...")
    with open(file_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    print(f"总行数: {total_lines:,}")
    
    # 分析数据格式
    if sample_data:
        print(f"\n数据格式分析 (基于前{len(sample_data)}行):")
        print(f"样本数据示例:")
        for i, data in enumerate(sample_data[:3]):
            print(f"  样本 {i+1}: {list(data.keys())}")
            if 'sentence1' in data:
                print(f"    sentence1: '{data['sentence1'][:50]}...'")
            if 'sentence2' in data:
                print(f"    sentence2: '{data['sentence2'][:50]}...'")
    
    # 分析句子长度分布
    if sentence_lengths:
        avg_length = sum(sentence_lengths) / len(sentence_lengths)
        min_length = min(sentence_lengths)
        max_length = max(sentence_lengths)
        
        print(f"\n句子长度分析:")
        print(f"  平均长度: {avg_length:.1f} 个单词")
        print(f"  最短: {min_length} 个单词")
        print(f"  最长: {max_length} 个单词")
    
    # 估算训练数据量
    total_sentences = total_lines * 2  # 每行有sentence1和sentence2
    total_tokens = total_sentences * avg_length if sentence_lengths else total_sentences * 10
    
    print(f"\n训练数据量估算:")
    print(f"  总句子数: {total_sentences:,}")
    print(f"  总tokens数: {total_tokens:,.0f}")
    print(f"  数据密度: {total_tokens / (file_size / 1024):.1f} tokens/KB")
    
    return {
        'file_size_mb': file_size / (1024*1024),
        'total_lines': total_lines,
        'total_sentences': total_sentences,
        'total_tokens': total_tokens,
        'avg_sentence_length': avg_length if sentence_lengths else 10,
        'sample_data': sample_data[:3]
    }

def estimate_training_time(data_info, gpu_model="RTX 4060 Ti"):
    """预估训练时间"""
    print(f"\n" + "="*80)
    print(f"训练时间预估 (GPU: {gpu_model})")
    print("="*80)
    
    total_tokens = data_info['total_tokens']
    total_sentences = data_info['total_sentences']
    
    # RTX 4060 Ti 性能参数
    gpu_params = {
        "RTX 4060 Ti": {
            "memory_gb": 16,
            "tokens_per_second": 2000,  # 估算值
            "batch_size": 8,
            "efficiency": 0.8
        }
    }
    
    if gpu_model in gpu_params:
        params = gpu_params[gpu_model]
    else:
        # 默认参数
        params = {
            "memory_gb": 8,
            "tokens_per_second": 1000,
            "batch_size": 4,
            "efficiency": 0.7
        }
    
    # 计算训练时间
    tokens_per_epoch = total_tokens
    epochs = 3  # 推荐3个epoch
    
    # 每epoch时间
    time_per_epoch = tokens_per_epoch / (params['tokens_per_second'] * params['efficiency'])
    
    # 总训练时间
    total_training_time = time_per_epoch * epochs
    
    print(f"GPU配置: {gpu_model}")
    print(f"  显存: {params['memory_gb']} GB")
    print(f"  批次大小: {params['batch_size']}")
    print(f"  处理速度: {params['tokens_per_second']} tokens/秒")
    
    print(f"\n训练参数:")
    print(f"  总tokens: {total_tokens:,.0f}")
    print(f"  训练轮数: {epochs}")
    print(f"  每轮tokens: {tokens_per_epoch:,.0f}")
    
    print(f"\n时间预估:")
    print(f"  每轮时间: {time_per_epoch/60:.1f} 分钟")
    print(f"  总训练时间: {total_training_time/60:.1f} 分钟 ({total_training_time/3600:.1f} 小时)")
    
    # 不同配置的预估
    print(f"\n不同配置预估:")
    configs = [
        ("快速训练", 1, 1),
        ("标准训练", 3, 1),
        ("高质量训练", 5, 2)
    ]
    
    for config_name, epochs, batch_multiplier in configs:
        time_per_epoch_adj = time_per_epoch / batch_multiplier
        total_time = time_per_epoch_adj * epochs
        print(f"  {config_name}: {epochs}轮, {total_time/60:.1f}分钟")
    
    return {
        'total_training_time_hours': total_training_time / 3600,
        'time_per_epoch_minutes': time_per_epoch / 60,
        'recommended_epochs': epochs,
        'gpu_config': params
    }

def estimate_training_results():
    """预估训练成果"""
    print(f"\n" + "="*80)
    print("预期训练成果")
    print("="*80)
    
    print("基于SNLI数据微调GPT-2的预期改进:")
    print()
    
    print("【压缩性能改进】")
    print("  当前表现:")
    print("    - 成功率: 55%")
    print("    - 平均压缩率: 3.41x")
    print("    - 编码效率: 54.8%")
    print()
    
    print("  预期改进:")
    print("    - 成功率: 55% → 80-90%")
    print("    - 平均压缩率: 3.41x → 4.5-5.0x")
    print("    - 编码效率: 54.8% → 70-80%")
    print("    - 长文本处理: 显著改善")
    print()
    
    print("【具体改进领域】")
    print("  ✅ 自然语言推理句子")
    print("  ✅ 描述性文本")
    print("  ✅ 复杂语法结构")
    print("  ✅ 专有名词处理")
    print("  ✅ 长句子压缩")
    print()
    
    print("【测试验证计划】")
    print("  1. 使用相同SNLI测试集验证")
    print("  2. 对比微调前后的性能")
    print("  3. 分析改进的具体方面")
    print("  4. 生成详细对比报告")

if __name__ == "__main__":
    # 分析训练数据
    data_info = analyze_snli_training_data()
    
    if data_info:
        # 预估训练时间
        time_info = estimate_training_time(data_info, "RTX 4060 Ti")
        
        # 预估训练成果
        estimate_training_results()
        
        print(f"\n" + "="*80)
        print("总结")
        print("="*80)
        print(f"📊 数据量: {data_info['total_sentences']:,} 个句子")
        print(f"⏰ 预估时间: {time_info['total_training_time_hours']:.1f} 小时")
        print(f"🎯 预期改进: 成功率 55% → 80-90%")
        print(f"🚀 准备就绪，等待您的开始指令！")
