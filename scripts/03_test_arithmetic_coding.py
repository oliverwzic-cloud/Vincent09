#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤3: 测试算术编码压缩
"""

import sys
import io
from pathlib import Path

# 设置stdout为UTF-8编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
from src.compression.arithmetic_encoder import SimpleArithmeticEncoder, IntegerArithmeticEncoder
from src.compression.arithmetic_decoder import SimpleArithmeticDecoder, IntegerArithmeticDecoder
import json
import numpy as np


def test_simple_arithmetic_coding(text: str, model_id: str = "gpt2"):
    """
    测试简化版算术编码
    
    Args:
        text: 要压缩的文本
        model_id: 使用的模型
    """
    print("="*80)
    print("测试简化版算术编码 (Simplified Arithmetic Coding)")
    print("="*80)
    
    # 1. 提取概率
    print("\n[步骤 1/5] 提取概率分布...")
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    # 获取token文本
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    print(f"文本: '{text}'")
    print(f"Tokens: {token_texts}")
    print(f"Token IDs: {tokens}")
    print(f"提取了 {len(probs_list)} 个概率分布")
    
    # 2. 算术编码
    print("\n[步骤 2/5] 算术编码...")
    encoder = SimpleArithmeticEncoder()
    binary_data, metadata = encoder.encode_to_binary(tokens, probs_list)
    
    print(f"\n编码完成:")
    print(f"  编码值: {metadata['encoded_value']:.15f}")
    print(f"  最终区间: [{metadata['low']:.15f}, {metadata['high']:.15f})")
    
    # 3. 算术解码
    print("\n[步骤 3/5] 算术解码...")
    decoder = SimpleArithmeticDecoder()
    decoded_tokens = decoder.decode_from_binary(binary_data, probs_list, len(tokens))
    
    # 4. 验证正确性
    print("\n[步骤 4/5] 验证正确性...")
    decoded_text = extractor.tokenizer.decode(decoded_tokens)
    
    print(f"原始文本: '{text}'")
    print(f"解码文本: '{decoded_text}'")
    print(f"原始tokens: {tokens}")
    print(f"解码tokens: {decoded_tokens}")
    
    is_correct = (tokens == decoded_tokens)
    if is_correct:
        print("[OK] 验证成功! 解码结果与原始完全一致")
    else:
        print("[FAIL] 验证失败! 解码结果不一致")
        return None
    
    # 5. 计算压缩统计
    print("\n[步骤 5/5] 计算压缩统计...")
    stats = encoder.calculate_compression_stats(text, tokens, probs_list, metadata)
    
    return stats, metadata, tokens, token_texts


def test_integer_arithmetic_coding(text: str, model_id: str = "gpt2"):
    """
    测试整数版算术编码（生产级）
    
    Args:
        text: 要压缩的文本
        model_id: 使用的模型
    """
    print("\n\n")
    print("="*80)
    print("测试整数算术编码 (Integer Arithmetic Coding - Production Grade)")
    print("="*80)
    
    # 1. 提取概率
    print("\n[步骤 1/4] 提取概率分布...")
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    print(f"文本: '{text}'")
    print(f"Tokens: {token_texts}")
    
    # 2. 整数算术编码
    print("\n[步骤 2/4] 整数算术编码...")
    encoder = IntegerArithmeticEncoder(precision=32)
    compressed_data = encoder.encode(tokens, probs_list)
    
    print(f"\n压缩数据大小: {len(compressed_data)} 字节 ({len(compressed_data)*8} 比特)")
    
    # 3. 整数算术解码
    print("\n[步骤 3/4] 整数算术解码...")
    decoder = IntegerArithmeticDecoder(precision=32)
    decoded_tokens = decoder.decode(compressed_data, probs_list, len(tokens))
    
    # 4. 验证
    print("\n[步骤 4/4] 验证正确性...")
    decoded_text = extractor.tokenizer.decode(decoded_tokens)
    
    print(f"原始文本: '{text}'")
    print(f"解码文本: '{decoded_text}'")
    
    is_correct = (tokens == decoded_tokens)
    if is_correct:
        print("[OK] 验证成功! 整数算术编码工作正常")
    else:
        print("[FAIL] 验证失败!")
    
    return {
        'compressed_bytes': len(compressed_data),
        'compressed_bits': len(compressed_data) * 8,
        'is_correct': is_correct
    }


def print_compression_report(stats: dict, tokens: list, token_texts: list):
    """
    打印详细的压缩报告
    
    Args:
        stats: 压缩统计信息
        tokens: token ID列表
        token_texts: token文本列表
    """
    print("\n\n")
    print("="*80)
    print("                        压缩分析报告")
    print("="*80)
    
    # 基本信息
    print("\n【基本信息】")
    print(f"  原始文本: '{stats['original_text']}'")
    print(f"  Token数量: {stats['num_tokens']}")
    print(f"  Tokens: {token_texts}")
    
    # 大小对比
    print("\n【大小对比】")
    print(f"  原始大小 (UTF-8):         {stats['original_bytes']:3d} 字节 = {stats['original_bits']:3d} 比特")
    print(f"  压缩后大小 (理论):        {stats['compressed_bits_theoretical']//8:3d} 字节 = {stats['compressed_bits_theoretical']:3d} 比特")
    print(f"  压缩后大小 (实际):        {stats['compressed_bytes_actual']:3d} 字节 = {stats['compressed_bits_actual']:3d} 比特")
    
    # 压缩率
    print("\n【压缩率】")
    print(f"  理论压缩率:  {stats['compression_ratio_theoretical']:.2f}x")
    print(f"  实际压缩率:  {stats['compression_ratio_actual']:.2f}x")
    print(f"  节省空间:    {stats['savings_vs_utf8']} 比特 ({stats['savings_percentage']:.1f}%)")
    
    # 每token平均比特数
    print("\n【效率分析】")
    print(f"  理论每token比特数:  {stats['bits_per_token_theoretical']:.2f} bits/token")
    print(f"  实际每token比特数:  {stats['bits_per_token_actual']:.2f} bits/token")
    print(f"  交叉熵:            {stats['cross_entropy_bits']:.2f} bits")
    print(f"  熵 (理论最优):      {stats['entropy_bits']:.2f} bits")
    print(f"  编码效率:          {stats['efficiency']:.2%}")
    
    # 与传统方法对比
    print("\n【与传统方法对比】")
    import gzip
    import bz2
    
    text_bytes = stats['original_text'].encode('utf-8')
    gzip_size = len(gzip.compress(text_bytes))
    bz2_size = len(bz2.compress(text_bytes))
    
    print(f"  原始 UTF-8:        {stats['original_bytes']:3d} 字节  (1.00x)")
    print(f"  gzip:             {gzip_size:3d} 字节  ({stats['original_bytes']/gzip_size:.2f}x)")
    print(f"  bz2:              {bz2_size:3d} 字节  ({stats['original_bytes']/bz2_size:.2f}x)")
    print(f"  算术编码+GPT2:     {stats['compressed_bytes_actual']:3d} 字节  ({stats['compression_ratio_actual']:.2f}x)")
    
    # 结论
    print("\n【结论】")
    if stats['compression_ratio_actual'] > 1.5:
        print(f"  [+] 压缩效果显著! 达到了 {stats['compression_ratio_actual']:.2f}x 的压缩率")
    elif stats['compression_ratio_actual'] > 1.0:
        print(f"  [~] 有一定压缩效果 ({stats['compression_ratio_actual']:.2f}x)")
    else:
        print(f"  [-] 压缩效果不佳，可能是文本太短或模型预测不准确")
    
    print("\n  说明: 对于如此短的文本，传统压缩方法会因为头部开销而表现较差。")
    print("       基于模型的压缩在较长文本上会有更好的表现。")
    
    print("="*80)


def save_results(stats: dict, output_dir: str = "experiments/01_baseline"):
    """
    保存压缩结果
    
    Args:
        stats: 统计信息
        output_dir: 输出目录
    """
    output_path = Path(output_dir) / "compression_results.json"
    
    # 转换numpy类型为Python原生类型
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    serializable_stats = {k: convert_to_serializable(v) for k, v in stats.items()}
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_stats, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_path}")


def main():
    """主测试函数"""
    print("\n")
    print("+" + "="*78 + "+")
    print("|" + " "*16 + "Arithmetic Coding Compression Test" + " "*16 + "|")
    print("+" + "="*78 + "+")
    
    # 测试文本
    text = "I have a dog"
    model_id = "gpt2"
    
    # 测试简化版
    result = test_simple_arithmetic_coding(text, model_id)
    
    if result:
        stats, metadata, tokens, token_texts = result
        
        # 打印报告
        print_compression_report(stats, tokens, token_texts)
        
        # 保存结果
        save_results(stats)
        
        # 测试整数版本
        print("\n\n" + "-"*80)
        print("额外测试: 整数算术编码 (更适合长文本)")
        print("-"*80)
        integer_result = test_integer_arithmetic_coding(text, model_id)
        
        print("\n\n[OK] 所有测试完成!")
        print(f"\n下一步建议:")
        print(f"  1. 测试更长的文本以获得更好的压缩率")
        print(f"  2. 在特定领域数据上微调模型")
        print(f"  3. 对比微调前后的压缩效果")
    else:
        print("\n[FAIL] 测试失败")


if __name__ == "__main__":
    main()

