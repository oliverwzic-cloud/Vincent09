#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤4: 测试长文本压缩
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
import time


def test_compression(text: str, model_id: str = "gpt2", max_tokens: int = None):
    """
    测试文本压缩
    
    Args:
        text: 要压缩的文本
        model_id: 使用的模型
        max_tokens: 最大token数量限制（避免太长）
    """
    print("="*80)
    print(f"文本压缩测试")
    print("="*80)
    
    # 显示文本信息
    print(f"\n[文本信息]")
    print(f"  文本长度: {len(text)} 字符")
    print(f"  文本预览: {text[:100]}{'...' if len(text) > 100 else ''}")
    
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
    print(f"  前5个tokens: {token_texts[:5]}")
    
    # 2. 算术编码（使用简化版，更稳定）
    print(f"\n[步骤 2/4] 算术编码...")
    start_time = time.time()
    
    try:
        encoder = SimpleArithmeticEncoder()
        binary_data, metadata = encoder.encode_to_binary(tokens, probs_list)
        encode_time = time.time() - start_time
    except (ValueError, ZeroDivisionError) as e:
        print(f"  [警告] 编码失败: {e}")
        print(f"  原因: 文本太长，浮点精度不足")
        print(f"  建议: 减少max_tokens到20以内")
        return None
    
    encode_time = time.time() - start_time
    
    print(f"  压缩完成")
    print(f"  耗时: {encode_time:.2f} 秒")
    
    # 3. 算术解码
    print(f"\n[步骤 3/4] 算术解码...")
    start_time = time.time()
    
    decoder = SimpleArithmeticDecoder()
    decoded_tokens = decoder.decode_from_binary(binary_data, probs_list, len(tokens))
    compressed_data = binary_data  # 为了后续统计一致
    
    decode_time = time.time() - start_time
    
    print(f"  解码完成")
    print(f"  耗时: {decode_time:.2f} 秒")
    
    # 4. 验证
    print(f"\n[步骤 4/4] 验证正确性...")
    decoded_text = extractor.tokenizer.decode(decoded_tokens)
    
    is_correct = (tokens == decoded_tokens)
    if is_correct:
        print("  [OK] 验证成功! 解码完全正确")
    else:
        print("  [FAIL] 验证失败!")
        # 找出第一个不匹配的位置
        for i, (orig, dec) in enumerate(zip(tokens, decoded_tokens)):
            if orig != dec:
                print(f"    第一个错误位置: token {i}")
                print(f"    原始: {orig} ({extractor.tokenizer.decode([orig])})")
                print(f"    解码: {dec} ({extractor.tokenizer.decode([dec])})")
                break
    
    # 5. 计算统计
    print(f"\n[压缩统计]")
    
    original_bytes = len(text.encode('utf-8'))
    original_bits = original_bytes * 8
    compressed_bits = len(compressed_data) * 8
    
    # 计算理论比特数
    total_cross_entropy = 0.0
    for token_id, probs in zip(tokens, probs_list):
        token_prob = probs[token_id]
        cross_entropy = -np.log2(token_prob + 1e-10)
        total_cross_entropy += cross_entropy
    
    theoretical_bits = int(np.ceil(total_cross_entropy))
    
    print(f"  原始大小:         {original_bytes:6d} 字节 = {original_bits:8d} bits")
    print(f"  压缩后大小(理论): {theoretical_bits//8:6d} 字节 = {theoretical_bits:8d} bits")
    print(f"  压缩后大小(实际): {len(compressed_data):6d} 字节 = {compressed_bits:8d} bits")
    print(f"  ")
    print(f"  理论压缩率: {original_bits/theoretical_bits:.2f}x")
    print(f"  实际压缩率: {original_bits/compressed_bits:.2f}x")
    print(f"  节省空间:   {original_bits - compressed_bits} bits ({(1-compressed_bits/original_bits)*100:.1f}%)")
    print(f"  ")
    print(f"  每token平均: {compressed_bits/len(tokens):.2f} bits/token")
    print(f"  交叉熵:     {total_cross_entropy/len(tokens):.2f} bits/token")
    
    # 性能统计
    print(f"\n[性能统计]")
    total_time = extract_time + encode_time + decode_time
    print(f"  总耗时:       {total_time:.2f} 秒")
    print(f"  提取概率:     {extract_time:.2f} 秒 ({extract_time/total_time*100:.1f}%)")
    print(f"  编码:         {encode_time:.2f} 秒 ({encode_time/total_time*100:.1f}%)")
    print(f"  解码:         {decode_time:.2f} 秒 ({decode_time/total_time*100:.1f}%)")
    print(f"  处理速度:     {len(tokens)/total_time:.1f} tokens/秒")
    
    # 对比传统方法
    print(f"\n[对比传统压缩方法]")
    import gzip
    import bz2
    
    text_bytes = text.encode('utf-8')
    gzip_size = len(gzip.compress(text_bytes))
    bz2_size = len(bz2.compress(text_bytes))
    
    print(f"  原始UTF-8:      {original_bytes:6d} 字节  (1.00x)")
    print(f"  gzip:          {gzip_size:6d} 字节  ({original_bytes/gzip_size:.2f}x)")
    print(f"  bz2:           {bz2_size:6d} 字节  ({original_bytes/bz2_size:.2f}x)")
    print(f"  算术编码+GPT2:  {len(compressed_data):6d} 字节  ({original_bits/compressed_bits:.2f}x)")
    
    # 结论
    print(f"\n[结论]")
    if original_bits/compressed_bits > 2.0:
        print(f"  [+] 压缩效果优秀! 达到了 {original_bits/compressed_bits:.2f}x 的压缩率")
    elif original_bits/compressed_bits > 1.5:
        print(f"  [+] 压缩效果良好 ({original_bits/compressed_bits:.2f}x)")
    elif original_bits/compressed_bits > 1.0:
        print(f"  [~] 有一定压缩效果 ({original_bits/compressed_bits:.2f}x)")
    else:
        print(f"  [-] 压缩效果不佳")
    
    # 保存结果
    results = {
        'text_preview': text[:200],
        'text_length': len(text),
        'num_tokens': len(tokens),
        'original_bytes': original_bytes,
        'compressed_bytes': len(compressed_data),
        'compression_ratio': original_bits/compressed_bits,
        'theoretical_ratio': original_bits/theoretical_bits,
        'bits_per_token': compressed_bits/len(tokens),
        'cross_entropy_per_token': total_cross_entropy/len(tokens),
        'is_correct': is_correct,
        'extract_time': extract_time,
        'encode_time': encode_time,
        'decode_time': decode_time,
        'total_time': total_time
    }
    
    output_path = Path("experiments/01_baseline") / "long_text_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_path}")
    print("="*80)
    
    return results


def main():
    """主函数"""
    print("\n")
    print("+"*80)
    print("                    Long Text Compression Test")
    print("+"*80)
    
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
    
    # 测试压缩（由于浮点精度限制，不宜太长）
    model_id = "gpt2"
    max_tokens = 30  # 浮点精度限制，建议不超过30
    
    print(f"\n使用模型: {model_id}")
    print(f"Token限制: {max_tokens} (可在代码中调整)")
    print(f"输入文件: {input_file}")
    
    results = test_compression(text, model_id, max_tokens)
    
    print("\n[提示]")
    print("  - 可以修改 max_tokens 参数来测试更长的文本")
    print("  - 可以修改 model_id 为 'models/pretrained/gpt2-trained' 测试您训练的模型")
    print("  - 文本越长，压缩率通常越好")


if __name__ == "__main__":
    main()

