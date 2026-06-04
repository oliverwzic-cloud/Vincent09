#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤12: 实用批量测试
块大小=12，平衡压缩率和精度的最佳选择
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

def test_text(text, model_id, block_size):
    """测试单个文本"""
    extractor = ProbabilityExtractor(model_id)
    probs_list, tokens = extractor.extract(text)
    
    encoder = UltraArithmeticEncoder(block_size=block_size)
    compressed, _ = encoder.encode_with_metadata(tokens, probs_list)
    
    decoder = UltraArithmeticDecoder(block_size=block_size)
    decoded = decoder.decode(compressed, probs_list, len(tokens))
    
    is_correct = (tokens == decoded)
    
    original_bytes = len(text.encode('utf-8'))
    ratio = (original_bytes * 8) / (len(compressed) * 8)
    
    import gzip
    gzip_size = len(gzip.compress(text.encode('utf-8')))
    vs_gzip = ratio / (original_bytes / gzip_size) if gzip_size > 0 else 0
    
    return {
        'text': text,
        'tokens': len(tokens),
        'ratio': ratio,
        'correct': is_correct,
        'vs_gzip': vs_gzip,
        'compressed_bytes': len(compressed)
    }

def main():
    print("="*80)
    print("        Practical Batch Test - Block Size Optimization")
    print("="*80)
    
    # 测试文本（10个tokens左右）
    texts = [
        "I have a dog named Max.",
        "Hello world! How are you doing?",
        "Python is very powerful and easy.",
        "The cat sleeps on the soft mat.",
        "Machine learning works amazingly well today.",
        "I love my beautiful golden retriever.",
        "The quick brown fox jumps quickly.",
        "Natural language processing is fascinating stuff.",
        "Deep learning models are very accurate now.",
        "Artificial intelligence is transforming everything rapidly.",
    ]
    
    # 测试不同块大小
    for block_size in [10, 12, 15]:
        print(f"\n{'='*80}")
        print(f"Block Size = {block_size}")
        print(f"{'='*80}")
        
        results = []
        for i, text in enumerate(texts, 1):
            result = test_text(text, "gpt2", block_size)
            results.append(result)
            
            status = "[OK]" if result['correct'] else "[FAIL]"
            print(f"[{i:2d}] {status} {result['tokens']:2d}T, {result['ratio']:.2f}x, {result['compressed_bytes']:3d}B - '{result['text'][:45]}...'")
        
        # 统计
        correct = sum(1 for r in results if r['correct'])
        avg_ratio = np.mean([r['ratio'] for r in results if r['correct']]) if correct > 0 else 0
        avg_vs_gzip = np.mean([r['vs_gzip'] for r in results if r['correct']]) if correct > 0 else 0
        
        print(f"\n汇总: {correct}/{len(results)} 正确 ({correct/len(results)*100:.0f}%), 平均{avg_ratio:.2f}x, vs gzip {avg_vs_gzip:.2f}x")
    
    print(f"\n{'='*80}")
    print("推荐:")
    print("  - 块大小10: 最高精度保证")
    print("  - 块大小12: 平衡选择 (推荐)")
    print("  - 块大小15: 高压缩但精度有风险")
    print("="*80)

if __name__ == "__main__":
    main()












