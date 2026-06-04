#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤7: 短文本高压缩率测试（块大小15）
"""

import sys
import io
from pathlib import Path

# 设置stdout为UTF-8编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
from src.compression.simple_ac import PracticalArithmeticEncoder, PracticalArithmeticDecoder
import json
import numpy as np
import time


def compress_short_text(text: str, model_id: str = "gpt2", block_size: int = 15):
    """
    压缩短文本以获得高压缩率
    
    Args:
        text: 要压缩的文本
        model_id: 使用的模型
        block_size: 块大小（默认15获得最高压缩率）
    """
    print("="*80)
    print(f"短文本高压缩率测试 (块大小={block_size})")
    print("="*80)
    
    # 显示文本信息
    print(f"\n[文本信息]")
    print(f"  原始文本: '{text}'")
    print(f"  字符数: {len(text)}")
    print(f"  UTF-8大小: {len(text.encode('utf-8'))} 字节")
    
    # 1. 提取概率
    print(f"\n[步骤 1/4] 提取概率分布...")
    start_time = time.time()
    
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    extract_time = time.time() - start_time
    
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    
    print(f"  提取了 {len(probs_list)} 个概率分布")
    print(f"  耗时: {extract_time:.2f} 秒")
    print(f"  Tokens: {token_texts}")
    
    # 检查token数量
    num_blocks = (len(tokens) + block_size - 1) // block_size
    print(f"  预计分块数: {num_blocks}")
    
    if len(tokens) > block_size * 2:
        print(f"\n  [警告] Token数量({len(tokens)})较多，可能影响精度")
        print(f"  建议: 使用更短的文本（{block_size}个tokens以内最佳）")
    
    # 2. 算术编码
    print(f"\n[步骤 2/4] 算术编码 (块大小={block_size})...")
    start_time = time.time()
    
    try:
        # 使用指定块大小
        from src.compression.simple_ac import BlockACEncoder
        encoder_wrapper = BlockACEncoder(block_size=block_size)
        compressed_data, block_sizes = encoder_wrapper.encode(tokens, probs_list)
        encode_time = time.time() - start_time
        
        num_blocks = len(block_sizes)
        
        print(f"  编码成功!")
        print(f"  压缩数据大小: {len(compressed_data)} 字节 ({len(compressed_data)*8} bits)")
        print(f"  实际分块数: {num_blocks}")
        print(f"  块大小列表: {block_sizes}")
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
        decoder_wrapper = BlockACEncoder(block_size=block_size)
        decoded_tokens = decoder_wrapper.decode(compressed_data, probs_list)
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
    
    print(f"  原始文本: '{text}'")
    print(f"  解码文本: '{decoded_text}'")
    print(f"  Token匹配: {is_correct}")
    
    if is_correct:
        print(f"  [OK] 验证成功! 100%精度 无损压缩")
    else:
        print(f"  [FAIL] 验证失败! 存在解码错误")
        # 显示错误详情
        errors = sum(1 for a, b in zip(tokens, decoded_tokens) if a != b)
        accuracy = 100 * (1 - errors / len(tokens))
        print(f"  准确率: {accuracy:.1f}% ({len(tokens)-errors}/{len(tokens)} 正确)")
        
        for i, (orig, dec) in enumerate(zip(tokens, decoded_tokens)):
            if orig != dec:
                print(f"  第一个错误: 位置{i}, 原始={orig}('{token_texts[i]}'), 解码={dec}")
                break
    
    # 5. 计算统计信息
    print(f"\n{'='*80}")
    print(f"                        压缩报告")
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
    print(f"  文本长度: {len(text)} 字符")
    print(f"  Token数量: {len(tokens)}")
    print(f"  分块数量: {num_blocks}")
    print(f"  块大小设置: {block_size} tokens/块")
    print(f"  实际块大小: {block_sizes}")
    
    print(f"\n【大小对比】")
    print(f"  原始UTF-8:     {original_bytes:3d} 字节 = {original_bits:4d} bits")
    print(f"  理论压缩后:    {theoretical_bits//8:3d} 字节 = {theoretical_bits:4d} bits")
    print(f"  实际压缩后:    {len(compressed_data):3d} 字节 = {compressed_bits:4d} bits")
    
    # 对比传统方法
    import gzip
    import bz2
    
    text_bytes = text.encode('utf-8')
    gzip_size = len(gzip.compress(text_bytes))
    bz2_size = len(bz2.compress(text_bytes))
    
    print(f"  gzip:         {gzip_size:3d} 字节")
    print(f"  bz2:          {bz2_size:3d} 字节")
    
    print(f"\n【压缩率】")
    compression_ratio = original_bits / compressed_bits if compressed_bits > 0 else 0
    theoretical_ratio = original_bits / theoretical_bits if theoretical_bits > 0 else 0
    
    print(f"  实际压缩率:    {compression_ratio:.2f}x")
    print(f"  理论压缩率:    {theoretical_ratio:.2f}x")
    print(f"  编码效率:      {(theoretical_bits/compressed_bits)*100:.1f}%")
    print(f"  vs. gzip:     {compression_ratio / (original_bytes/gzip_size) if gzip_size > 0 else 0:.2f}x 更好")
    print(f"  节省空间:      {original_bits - compressed_bits} bits ({(1-compressed_bits/original_bits)*100:.1f}%)")
    
    print(f"\n【每token统计】")
    print(f"  实际每token:   {compressed_bits/len(tokens):.2f} bits")
    print(f"  理论每token:   {total_cross_entropy/len(tokens):.2f} bits")
    print(f"  UTF-8每token:  {original_bits/len(tokens):.2f} bits")
    
    print(f"\n【结论】")
    status_icon = "[OK]" if is_correct else "[WARN]"
    print(f"  {status_icon} 压缩率: {compression_ratio:.2f}x")
    print(f"  {status_icon} 解码精度: {'100%' if is_correct else f'{accuracy:.1f}%'}")
    
    if compression_ratio > 4.0:
        print(f"  [++] 压缩效果优秀!")
    elif compression_ratio > 3.0:
        print(f"  [+] 压缩效果良好!")
    elif compression_ratio > 2.0:
        print(f"  [~] 压缩效果一般")
    
    print(f"{'='*80}")
    
    # 保存结果
    results = {
        'text': text,
        'text_length': len(text),
        'num_tokens': len(tokens),
        'block_size': block_size,
        'num_blocks': num_blocks,
        'original_bytes': int(original_bytes),
        'compressed_bytes': int(len(compressed_data)),
        'compression_ratio': float(compression_ratio),
        'theoretical_ratio': float(theoretical_ratio),
        'is_correct': bool(is_correct),
        'accuracy': float(100.0 if is_correct else (100 * (1 - sum(1 for a, b in zip(tokens, decoded_tokens) if a != b) / len(tokens)))),
        'gzip_size': int(gzip_size),
        'tokens': tokens,
        'token_texts': token_texts
    }
    
    return results


def main():
    """主函数"""
    print("\n")
    print("="*80)
    print("           Short Text High Compression Test")
    print("="*80)
    
    # 推荐的短文本示例（10-15个tokens以内）
    test_texts = [
        # 约10个tokens
        "I have a dog named Max.",
        
        # 约12个tokens  
        "The quick brown fox jumps over the lazy dog.",
        
        # 约8个tokens
        "Hello world! How are you today?",
        
        # 约15个tokens
        "Machine learning is transforming the world in amazing ways."
    ]
    
    print(f"\n使用块大小: 15 (高压缩率模式)")
    print(f"推荐文本长度: 10-15 tokens (约50-80字符)")
    print(f"\n可用测试文本:")
    for i, text in enumerate(test_texts, 1):
        print(f"  {i}. \"{text}\"")
    
    # 读取用户文本或使用默认
    input_file = Path("data/raw/sample.txt")
    if input_file.exists():
        with open(input_file, 'r', encoding='utf-8') as f:
            user_text = f.read().strip()
        
        # 检查长度
        if len(user_text) > 100:
            print(f"\n[提示] 文件中的文本较长({len(user_text)}字符)")
            print(f"  为获得最佳效果，使用第一个测试文本")
            text = test_texts[0]
        else:
            text = user_text
            print(f"\n使用文件中的文本: \"{text}\"")
    else:
        text = test_texts[0]
        print(f"\n使用默认测试文本: \"{text}\"")
    
    # 压缩
    print(f"\n开始压缩测试...")
    results = compress_short_text(text, model_id="gpt2", block_size=15)
    
    if results:
        # 保存结果
        output_file = Path("experiments/01_baseline/short_text_results.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存: {output_file}")
        
        # 测试其他文本
        print(f"\n" + "="*80)
        print("批量测试其他短文本...")
        print("="*80)
        
        all_results = []
        for i, test_text in enumerate(test_texts[:3], 1):  # 测试前3个
            print(f"\n--- 测试 {i}/3 ---")
            result = compress_short_text(test_text, model_id="gpt2", block_size=15)
            if result:
                all_results.append(result)
        
        # 汇总统计
        if all_results:
            print(f"\n" + "="*80)
            print("汇总统计")
            print("="*80)
            
            avg_ratio = np.mean([r['compression_ratio'] for r in all_results])
            avg_accuracy = np.mean([r['accuracy'] for r in all_results])
            
            print(f"\n平均压缩率: {avg_ratio:.2f}x")
            print(f"平均精度: {avg_accuracy:.1f}%")
            print(f"全部正确: {all([r['is_correct'] for r in all_results])}")
            
            print(f"\n详细对比:")
            print(f"  {'文本':<45} {'Tokens':<8} {'压缩率':<10} {'精度'}")
            print(f"  {'-'*45} {'-'*8} {'-'*10} {'-'*10}")
            for r in all_results:
                text_preview = r['text'][:40] + "..." if len(r['text']) > 40 else r['text']
                accuracy_str = "100%" if r['is_correct'] else f"{r['accuracy']:.1f}%"
                print(f"  {text_preview:<45} {r['num_tokens']:<8} {r['compression_ratio']:<10.2f}x {accuracy_str}")


if __name__ == "__main__":
    main()

