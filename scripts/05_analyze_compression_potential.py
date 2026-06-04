#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤5: 分析压缩潜力（不实际编码，避免精度问题）
"""

import sys
import io
from pathlib import Path

# 设置stdout为UTF-8编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
import json
import numpy as np
import time


def analyze_compression_potential(text: str, model_id: str = "gpt2", max_tokens: int = None):
    """
    分析文本的压缩潜力（理论分析，不实际编码）
    
    Args:
        text: 要分析的文本
        model_id: 使用的模型
        max_tokens: 最大token数量限制
    """
    print("="*80)
    print(f"文本压缩潜力分析")
    print("="*80)
    
    # 显示文本信息
    print(f"\n[文本信息]")
    print(f"  原始长度: {len(text)} 字符")
    print(f"  UTF-8大小: {len(text.encode('utf-8'))} 字节")
    print(f"  文本预览: {text[:150]}{'...' if len(text) > 150 else ''}")
    
    # 1. 提取概率
    print(f"\n[步骤 1/2] 提取概率分布...")
    start_time = time.time()
    
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    extract_time = time.time() - start_time
    
    # 限制token数量
    if max_tokens and len(tokens) > max_tokens:
        print(f"  注意: Token数量({len(tokens)})超过分析限制({max_tokens})，截断处理")
        tokens = tokens[:max_tokens]
        probs_list = probs_list[:max_tokens]
        text = extractor.tokenizer.decode(tokens)
    
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    
    print(f"  提取了 {len(probs_list)} 个概率分布")
    print(f"  耗时: {extract_time:.2f} 秒")
    print(f"  前10个tokens: {token_texts[:10]}")
    
    # 2. 计算理论压缩率
    print(f"\n[步骤 2/2] 计算理论压缩率...")
    
    original_bytes = len(text.encode('utf-8'))
    original_bits = original_bytes * 8
    
    # 计算交叉熵和熵
    total_cross_entropy = 0.0
    total_entropy = 0.0
    token_stats = []
    
    for i, (token_id, probs) in enumerate(zip(tokens, probs_list)):
        token_prob = probs[token_id]
        cross_entropy_bits = -np.log2(token_prob + 1e-10)
        
        # 计算熵
        probs_safe = np.maximum(probs, 1e-10)
        entropy_bits = -np.sum(probs_safe * np.log2(probs_safe))
        
        total_cross_entropy += cross_entropy_bits
        total_entropy += entropy_bits
        
        # 收集统计信息
        if i < 20:  # 只保存前20个token的详细信息
            token_stats.append({
                'index': i,
                'token': extractor.tokenizer.decode([token_id]),
                'token_id': int(token_id),
                'probability': float(token_prob),
                'bits_needed': float(cross_entropy_bits),
                'entropy': float(entropy_bits)
            })
    
    # 理论压缩大小
    theoretical_bits = int(np.ceil(total_cross_entropy))
    theoretical_bytes = (theoretical_bits + 7) // 8  # 向上取整到字节
    
    # 计算压缩率
    compression_ratio_theoretical = original_bits / theoretical_bits if theoretical_bits > 0 else 0
    
    # 对比传统方法
    import gzip
    import bz2
    
    text_bytes = text.encode('utf-8')
    gzip_size = len(gzip.compress(text_bytes))
    bz2_size = len(bz2.compress(text_bytes))
    
    # 打印结果
    print(f"\n{'='*80}")
    print(f"                        压缩潜力分析报告")
    print(f"{'='*80}")
    
    print(f"\n【基本统计】")
    print(f"  Token数量:          {len(tokens)}")
    print(f"  平均token长度:      {len(text)/len(tokens):.2f} 字符/token")
    print(f"  处理耗时:           {extract_time:.2f} 秒")
    
    print(f"\n【大小对比】")
    print(f"  原始UTF-8:          {original_bytes:6d} 字节 = {original_bits:8d} bits")
    print(f"  理论压缩后:         {theoretical_bytes:6d} 字节 = {theoretical_bits:8d} bits")
    print(f"  gzip:              {gzip_size:6d} 字节")
    print(f"  bz2:               {bz2_size:6d} 字节")
    
    print(f"\n【压缩率】")
    print(f"  理论压缩率:         {compression_ratio_theoretical:.2f}x")
    print(f"  gzip压缩率:         {original_bytes/gzip_size:.2f}x")
    print(f"  bz2压缩率:          {original_bytes/bz2_size:.2f}x")
    print(f"  节省空间:           {original_bits - theoretical_bits} bits ({(1-theoretical_bits/original_bits)*100:.1f}%)")
    
    print(f"\n【每token统计】")
    print(f"  平均每token:        {total_cross_entropy/len(tokens):.2f} bits")
    print(f"  UTF-8平均:          {original_bits/len(tokens):.2f} bits")
    print(f"  理论最优(熵):       {total_entropy/len(tokens):.2f} bits")
    
    print(f"\n【前10个Token详情】")
    print(f"  {'序号':<4} {'Token':<15} {'概率':<12} {'需要比特数':<12}")
    print(f"  {'-'*4} {'-'*15} {'-'*12} {'-'*12}")
    for stat in token_stats[:10]:
        print(f"  {stat['index']:<4} {repr(stat['token']):<15} {stat['probability']:<12.4f} {stat['bits_needed']:<12.2f}")
    
    print(f"\n【结论】")
    if compression_ratio_theoretical > 3.0:
        print(f"  [++] 压缩潜力优秀! 理论可达 {compression_ratio_theoretical:.2f}x")
    elif compression_ratio_theoretical > 2.0:
        print(f"  [+] 压缩潜力良好! 理论可达 {compression_ratio_theoretical:.2f}x")
    elif compression_ratio_theoretical > 1.5:
        print(f"  [~] 有一定压缩潜力 ({compression_ratio_theoretical:.2f}x)")
    else:
        print(f"  [-] 压缩潜力有限 ({compression_ratio_theoretical:.2f}x)")
    
    if compression_ratio_theoretical > original_bytes/gzip_size:
        print(f"  [+] 理论上优于gzip压缩")
    
    print(f"\n【改进建议】")
    # 找出概率最低的几个token
    low_prob_tokens = sorted(token_stats, key=lambda x: x['probability'])[:5]
    print(f"  模型预测最差的tokens:")
    for stat in low_prob_tokens:
        print(f"    - '{stat['token']}': {stat['probability']:.4f} ({stat['probability']*100:.2f}%) → {stat['bits_needed']:.2f} bits")
    print(f"  ")
    print(f"  建议: 在包含这些词汇的数据上微调模型可以提升压缩率")
    
    print(f"{'='*80}")
    
    # 保存结果
    results = {
        'model_id': model_id,
        'text_preview': text[:200],
        'text_length': len(text),
        'num_tokens': len(tokens),
        'original_bytes': int(original_bytes),
        'original_bits': int(original_bits),
        'theoretical_bytes': int(theoretical_bytes),
        'theoretical_bits': int(theoretical_bits),
        'compression_ratio': float(compression_ratio_theoretical),
        'bits_per_token': float(total_cross_entropy / len(tokens)),
        'entropy_per_token': float(total_entropy / len(tokens)),
        'gzip_size': int(gzip_size),
        'bz2_size': int(bz2_size),
        'extract_time': float(extract_time),
        'token_stats': token_stats
    }
    
    output_path = Path("experiments/01_baseline") / "compression_potential.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_path}")
    
    return results


def main():
    """主函数"""
    print("\n")
    print("="*80)
    print("              Compression Potential Analysis")
    print("="*80)
    
    # 读取文本文件
    input_file = "data/raw/sample.txt"
    
    if not Path(input_file).exists():
        print(f"\n错误: 文件 {input_file} 不存在")
        print(f"请先将要测试的文本放入该文件中")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read().strip()
    
    if not text:
        print(f"\n错误: 文件 {input_file} 为空")
        return
    
    # 分析压缩潜力（可以处理任意长度）
    model_id = "gpt2"
    max_tokens = 200  # 只分析概率，不实际编码，所以可以处理更多tokens
    
    print(f"\n使用模型: {model_id}")
    print(f"分析限制: {max_tokens} tokens (可在代码中调整)")
    print(f"输入文件: {input_file}")
    
    results = analyze_compression_potential(text, model_id, max_tokens)
    
    print("\n[提示]")
    print("  - 此脚本只计算理论压缩率，不实际编码（避免精度问题）")
    print("  - 可以安全地分析很长的文本")
    print("  - 修改 model_id 为 'models/pretrained/gpt2-trained' 对比训练模型")
    print("  - 理论压缩率 = 基于交叉熵的最优压缩")


if __name__ == "__main__":
    main()

