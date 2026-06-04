#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生产级批量测试
块大小=12，最佳平衡点
"""

import sys
import io
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
from src.compression.ultra_precise_ac import UltraArithmeticEncoder, UltraArithmeticDecoder
import json
import numpy as np
import time

def compress_text(text: str, model_id: str = "gpt2", block_size: int = 12):
    """压缩单个文本"""
    # 提取概率
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    # 编码
    encoder = UltraArithmeticEncoder(block_size=block_size)
    compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
    
    # 解码
    decoder = UltraArithmeticDecoder(block_size=block_size)
    decoded = decoder.decode(compressed, probs_list, len(tokens))
    
    # 验证
    is_correct = (tokens == decoded)
    
    # 统计
    original_bytes = len(text.encode('utf-8'))
    original_bits = original_bytes * 8
    compressed_bits = len(compressed) * 8
    
    total_cross_entropy = sum(-np.log2(probs[token] + 1e-10) 
                              for token, probs in zip(tokens, probs_list))
    theoretical_bits = int(np.ceil(total_cross_entropy))
    
    import gzip, bz2
    gzip_size = len(gzip.compress(text.encode('utf-8')))
    bz2_size = len(bz2.compress(text.encode('utf-8')))
    
    ratio = original_bits / compressed_bits if compressed_bits > 0 else 0
    theoretical_ratio = original_bits / theoretical_bits if theoretical_bits > 0 else 0
    
    return {
        'text': text,
        'num_tokens': len(tokens),
        'original_bytes': original_bytes,
        'compressed_bytes': len(compressed),
        'theoretical_bits': theoretical_bits,
        'compression_ratio': ratio,
        'theoretical_ratio': theoretical_ratio,
        'encoding_efficiency': (theoretical_bits/compressed_bits)*100,
        'is_correct': is_correct,
        'gzip_size': gzip_size,
        'bz2_size': bz2_size,
        'vs_gzip': ratio / (original_bytes/gzip_size) if gzip_size > 0 else 0,
        'vs_bz2': ratio / (original_bytes/bz2_size) if bz2_size > 0 else 0,
    }

def main():
    print("\n")
    print("="*80)
    print("              PRODUCTION BATCH COMPRESSION TEST")
    print("              Block Size = 12 (Recommended)")
    print("="*80)
    
    # 完整测试集（涵盖6-12个tokens）
    test_texts = [
        # 基础测试
        "I have a dog.",
        "I have a dog named Max.",
        "Hello world! How are you?",
        "Machine learning works well.",
        
        # 实际应用场景
        "The quick brown fox jumps over.",
        "Python programming is fun and easy.",
        "Natural language processing is amazing.",
        "Deep learning models are very accurate.",
        "Artificial intelligence is transforming everything.",
        
        # 稍长文本
        "I love my beautiful golden retriever dog.",
        "Machine learning and deep learning are powerful.",
        "Natural language processing enables computer understanding.",
        "The quick brown fox jumps over the lazy dog today.",
        
        # 专业术语
        "Neural networks can learn complex patterns automatically.",
        "Transformer models revolutionized natural language processing completely.",
    ]
    
    print(f"\n[配置]")
    print(f"  模型: gpt2")
    print(f"  块大小: 12")
    print(f"  精度: 60位超高精度")
    print(f"  测试数量: {len(test_texts)}")
    
    print(f"\n[测试进行中...]")
    
    # 批量测试
    results = []
    for i, text in enumerate(test_texts, 1):
        print(f"\n[{i:2d}/{len(test_texts)}] ", end='', flush=True)
        
        try:
            result = compress_text(text, model_id="gpt2", block_size=12)
            results.append(result)
            
            status = "[OK]" if result['is_correct'] else "[FAIL]"
            text_display = text[:42] + "..." if len(text) > 45 else text
            print(f"{status} {result['num_tokens']:2d}T, {result['compression_ratio']:.2f}x - '{text_display}'")
            
        except Exception as e:
            print(f"[ERROR] {str(e)[:50]}")
    
    # 详细统计
    print(f"\n")
    print(f"="*80)
    print(f"                        最终统计报告")
    print(f"="*80)
    
    successful = [r for r in results if r['is_correct']]
    failed = [r for r in results if not r['is_correct']]
    
    print(f"\n【整体结果】")
    print(f"  总测试数: {len(results)}")
    print(f"  完全正确: {len(successful)} ({len(successful)/len(results)*100:.0f}%)")
    print(f"  有误差: {len(failed)} ({len(failed)/len(results)*100:.0f}%)")
    
    if successful:
        avg_tokens = np.mean([r['num_tokens'] for r in successful])
        avg_ratio = np.mean([r['compression_ratio'] for r in successful])
        avg_vs_gzip = np.mean([r['vs_gzip'] for r in successful])
        avg_vs_bz2 = np.mean([r['vs_bz2'] for r in successful])
        avg_efficiency = np.mean([r['encoding_efficiency'] for r in successful])
        
        print(f"\n【成功案例统计】")
        print(f"  平均Token数: {avg_tokens:.1f}")
        print(f"  平均压缩率: {avg_ratio:.2f}x")
        print(f"  vs. gzip: {avg_vs_gzip:.2f}x 更好")
        print(f"  vs. bz2: {avg_vs_bz2:.2f}x 更好")
        print(f"  编码效率: {avg_efficiency:.1f}%")
        
        # 按token数分组
        by_tokens = {}
        for r in successful:
            n = r['num_tokens']
            if n not in by_tokens:
                by_tokens[n] = []
            by_tokens[n].append(r['compression_ratio'])
        
        print(f"\n【按Token数量统计】")
        for n in sorted(by_tokens.keys()):
            ratios = by_tokens[n]
            print(f"  {n:2d} tokens: {len(ratios):2d}个测试, 平均压缩率 {np.mean(ratios):.2f}x")
    
    if failed:
        print(f"\n【失败案例】 ({len(failed)}个)")
        for r in failed:
            print(f"  - '{r['text'][:50]}...' ({r['num_tokens']} tokens)")
    
    # 保存结果
    output_file = Path("experiments/01_baseline/production_batch_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model_id': 'gpt2',
            'block_size': 12,
            'precision': '60-bit Decimal',
            'summary': {
                'total': len(results),
                'successful': len(successful),
                'failed': len(failed),
                'success_rate': len(successful)/len(results)*100,
                'avg_compression_ratio': avg_ratio if successful else 0,
                'avg_vs_gzip': avg_vs_gzip if successful else 0,
                'avg_efficiency': avg_efficiency if successful else 0
            },
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存: {output_file}")
    print(f"="*80)
    
    # 最终结论
    print(f"\n【最终结论】")
    print(f"  块大小12配置:")
    print(f"    - 成功率: {len(successful)/len(results)*100:.0f}%")
    print(f"    - 平均压缩率: {avg_ratio:.2f}x")
    print(f"    - 支持范围: 6-10 tokens")
    print(f"    - 推荐用于生产环境: {'YES' if len(successful)/len(results) >= 0.85 else 'MAYBE'}")
    
    if len(successful) == len(results):
        print(f"\n  [PERFECT] 所有测试100%通过!")
    elif len(successful) / len(results) >= 0.90:
        print(f"\n  [EXCELLENT] 90%+测试通过，可用于生产")
    elif len(successful) / len(results) >= 0.80:
        print(f"\n  [GOOD] 80%+测试通过，基本可用")
    else:
        print(f"\n  [WARNING] 成功率<80%，需进一步优化")

if __name__ == "__main__":
    main()












