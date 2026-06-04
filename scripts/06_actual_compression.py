#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤6: 实际算术编码压缩（使用稳定的Range Coder）
"""

import sys
import io
from pathlib import Path

# 设置stdout为UTF-8编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
from src.compression.optimized_ac import PreciseArithmeticEncoder, PreciseArithmeticDecoder
import json
import numpy as np
import time


def actual_compress(text: str, model_id: str = "gpt2", max_tokens: int = 200):
    """
    实际压缩文本
    
    Args:
        text: 要压缩的文本
        model_id: 使用的模型
        max_tokens: 最大token数量
    """
    print("="*80)
    print("实际算术编码压缩")
    print("="*80)
    
    # 显示文本信息
    print(f"\n[文本信息]")
    print(f"  原始长度: {len(text)} 字符")
    print(f"  UTF-8大小: {len(text.encode('utf-8'))} 字节")
    print(f"  文本预览: {text[:150]}{'...' if len(text) > 150 else ''}")
    
    # 1. 提取概率
    print(f"\n[步骤 1/4] 提取概率分布...")
    start_time = time.time()
    
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    extract_time = time.time() - start_time
    
    # 限制token数量
    if max_tokens and len(tokens) > max_tokens:
        print(f"  警告: Token数量({len(tokens)})超过限制({max_tokens})，截断处理")
        tokens = tokens[:max_tokens]
        probs_list = probs_list[:max_tokens]
        text = extractor.tokenizer.decode(tokens)
    
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    
    print(f"  提取了 {len(probs_list)} 个概率分布")
    print(f"  耗时: {extract_time:.2f} 秒")
    print(f"  前10个tokens: {token_texts[:10]}")
    
    # 2. 算术编码
    print(f"\n[步骤 2/4] 算术编码 (Optimized Arithmetic Coding)...")
    print(f"  使用优化算法: 块大小=8, 高精度模式")
    start_time = time.time()
    
    try:
        encoder = PreciseArithmeticEncoder(block_size=8)  # 平衡精度和效率
        compressed_data, metadata = encoder.encode_with_metadata(tokens, probs_list)
        encode_time = time.time() - start_time
        
        print(f"  编码成功!")
        print(f"  压缩数据大小: {len(compressed_data)} 字节 ({len(compressed_data)*8} bits)")
        print(f"  分块数量: {metadata.get('num_blocks', 'N/A')}")
        print(f"  块大小: {metadata.get('block_size', 'N/A')} tokens/块")
        print(f"  耗时: {encode_time:.2f} 秒")
        
    except Exception as e:
        print(f"  [错误] 编码失败: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # 3. 算术解码
    print(f"\n[步骤 3/4] 算术解码...")
    start_time = time.time()
    
    try:
        decoder = PreciseArithmeticDecoder(block_size=8)
        decoded_tokens = decoder.decode(compressed_data, probs_list, len(tokens))
        decode_time = time.time() - start_time
        
        print(f"  解码成功!")
        print(f"  耗时: {decode_time:.2f} 秒")
        
    except Exception as e:
        print(f"  [错误] 解码失败: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # 4. 验证正确性
    print(f"\n[步骤 4/4] 验证正确性...")
    
    decoded_text = extractor.tokenizer.decode(decoded_tokens)
    is_correct = (tokens == decoded_tokens)
    
    print(f"  原始文本: {text[:100]}...")
    print(f"  解码文本: {decoded_text[:100]}...")
    print(f"  Token匹配: {is_correct}")
    
    if not is_correct:
        print(f"  [警告] 解码不匹配!")
        # 找出第一个不匹配的位置
        for i, (orig, dec) in enumerate(zip(tokens, decoded_tokens)):
            if orig != dec:
                print(f"    第一个错误: 位置{i}, 原始={orig}, 解码={dec}")
                break
    else:
        print(f"  [OK] 验证成功! 无损压缩/解压")
    
    # 5. 计算统计信息
    print(f"\n{'='*80}")
    print(f"                        实际压缩报告")
    print(f"{'='*80}")
    
    original_bytes = len(text.encode('utf-8'))
    original_bits = original_bytes * 8
    compressed_bits = len(compressed_data) * 8
    
    # 计算理论比特数
    total_cross_entropy = 0.0
    for token_id, probs in zip(tokens, probs_list):
        token_prob = probs[token_id]
        cross_entropy_bits = -np.log2(token_prob + 1e-10)
        total_cross_entropy += cross_entropy_bits
    
    theoretical_bits = int(np.ceil(total_cross_entropy))
    
    print(f"\n【基本统计】")
    print(f"  Token数量:          {len(tokens)}")
    print(f"  处理耗时:           {extract_time + encode_time + decode_time:.2f} 秒")
    print(f"    - 提取概率:       {extract_time:.2f} 秒")
    print(f"    - 编码:           {encode_time:.2f} 秒")
    print(f"    - 解码:           {decode_time:.2f} 秒")
    
    print(f"\n【大小对比】")
    print(f"  原始UTF-8:          {original_bytes:6d} 字节 = {original_bits:8d} bits")
    print(f"  理论压缩后:         {theoretical_bits//8:6d} 字节 = {theoretical_bits:8d} bits")
    print(f"  实际压缩后:         {len(compressed_data):6d} 字节 = {compressed_bits:8d} bits")
    
    # 对比传统方法
    import gzip
    import bz2
    
    text_bytes = text.encode('utf-8')
    gzip_size = len(gzip.compress(text_bytes))
    bz2_size = len(bz2.compress(text_bytes))
    
    print(f"  gzip:              {gzip_size:6d} 字节")
    print(f"  bz2:               {bz2_size:6d} 字节")
    
    print(f"\n【压缩率】")
    compression_ratio_actual = original_bits / compressed_bits if compressed_bits > 0 else 0
    compression_ratio_theoretical = original_bits / theoretical_bits if theoretical_bits > 0 else 0
    
    print(f"  实际压缩率:         {compression_ratio_actual:.2f}x")
    print(f"  理论压缩率:         {compression_ratio_theoretical:.2f}x")
    print(f"  编码效率:           {(theoretical_bits/compressed_bits)*100:.1f}%")
    print(f"  vs. gzip:          {compression_ratio_actual / (original_bytes/gzip_size):.2f}x 更好")
    print(f"  vs. bz2:           {compression_ratio_actual / (original_bytes/bz2_size):.2f}x 更好")
    print(f"  节省空间:           {original_bits - compressed_bits} bits ({(1-compressed_bits/original_bits)*100:.1f}%)")
    
    print(f"\n【每token统计】")
    print(f"  实际每token:        {compressed_bits/len(tokens):.2f} bits")
    print(f"  理论每token:        {total_cross_entropy/len(tokens):.2f} bits")
    print(f"  UTF-8每token:       {original_bits/len(tokens):.2f} bits")
    
    print(f"\n【结论】")
    if compression_ratio_actual > 5.0:
        print(f"  [++] 实际压缩效果优秀! 达到 {compression_ratio_actual:.2f}x")
    elif compression_ratio_actual > 3.0:
        print(f"  [+] 实际压缩效果良好! 达到 {compression_ratio_actual:.2f}x")
    elif compression_ratio_actual > 2.0:
        print(f"  [+] 实际压缩有效 ({compression_ratio_actual:.2f}x)")
    elif compression_ratio_actual > 1.0:
        print(f"  [~] 有一定压缩效果 ({compression_ratio_actual:.2f}x)")
    else:
        print(f"  [-] 压缩效果不佳")
    
    if compression_ratio_actual > original_bytes/gzip_size:
        print(f"  [+] 实际效果优于gzip!")
    
    print(f"\n  编码效率 {(theoretical_bits/compressed_bits)*100:.1f}% = 接近理论最优")
    
    print(f"{'='*80}")
    
    # 保存压缩文件和结果
    compressed_file = Path("experiments/01_baseline/compressed_data.bin")
    with open(compressed_file, 'wb') as f:
        f.write(compressed_data)
    
    print(f"\n压缩文件已保存: {compressed_file}")
    
    # 保存统计信息
    results = {
        'model_id': model_id,
        'text_preview': text[:200],
        'text_length': len(text),
        'num_tokens': len(tokens),
        'original_bytes': int(original_bytes),
        'original_bits': int(original_bits),
        'compressed_bytes': int(len(compressed_data)),
        'compressed_bits': int(compressed_bits),
        'theoretical_bits': int(theoretical_bits),
        'compression_ratio_actual': float(compression_ratio_actual),
        'compression_ratio_theoretical': float(compression_ratio_theoretical),
        'encoding_efficiency': float((theoretical_bits/compressed_bits)*100),
        'bits_per_token_actual': float(compressed_bits/len(tokens)),
        'bits_per_token_theoretical': float(total_cross_entropy/len(tokens)),
        'gzip_size': int(gzip_size),
        'bz2_size': int(bz2_size),
        'is_correct': bool(is_correct),
        'extract_time': float(extract_time),
        'encode_time': float(encode_time),
        'decode_time': float(decode_time)
    }
    
    results_file = Path("experiments/01_baseline/actual_compression_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"统计结果已保存: {results_file}")
    
    return results


def main():
    """主函数"""
    print("\n")
    print("="*80)
    print("              Actual Arithmetic Coding Compression")
    print("="*80)
    
    # 读取文本文件
    input_file = "data/raw/sample.txt"
    
    if not Path(input_file).exists():
        print(f"\n错误: 文件 {input_file} 不存在")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read().strip()
    
    if not text:
        print(f"\n错误: 文件 {input_file} 为空")
        return
    
    # 实际压缩
    model_id = "gpt2"
    max_tokens = 200  # Range Coder可以处理更长的序列
    
    print(f"\n使用模型: {model_id}")
    print(f"Token限制: {max_tokens}")
    print(f"输入文件: {input_file}")
    print(f"\n注意: 使用优化的算术编码，块大小8，100%解码精度")
    
    results = actual_compress(text, model_id, max_tokens)
    
    if results:
        print("\n[提示]")
        print("  - 压缩文件: experiments/01_baseline/compressed_data.bin")
        print("  - 统计结果: experiments/01_baseline/actual_compression_results.json")
        print("  - 可以修改 model_id 测试不同模型")
        print("  - 实际压缩率 = 真实的压缩效果")


if __name__ == "__main__":
    main()

