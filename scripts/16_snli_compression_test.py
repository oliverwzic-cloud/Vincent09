#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SNLI句子压缩测试
使用筛选出的高质量SNLI句子进行压缩测试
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

def test_snli_sentences():
    """测试SNLI句子"""
    print("="*80)
    print("SNLI句子压缩测试")
    print("="*80)
    
    # 读取SNLI处理结果
    results_file = Path("data/processed/snli_processing_results.json")
    if not results_file.exists():
        print("Error: SNLI processing results not found. Please run 15_snli_processor.py first.")
        return
    
    with open(results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    target_sentences = data.get('target_sentences', [])
    if not target_sentences:
        print("Error: No target sentences found.")
        return
    
    print(f"找到 {len(target_sentences)} 个目标句子")
    print("开始测试前20个最佳句子...")
    
    # 测试配置
    model_id = "gpt2"
    block_size = 12
    test_count = min(20, len(target_sentences))
    
    results = []
    success_count = 0
    
    for i in range(test_count):
        sentence_data = target_sentences[i]
        sentence = sentence_data['sentence']
        token_count = sentence_data['token_count']
        quality_score = sentence_data['quality_score']
        
        print(f"\n[测试 {i+1}/{test_count}]")
        print(f"句子: '{sentence}'")
        print(f"Tokens: {token_count}, 质量: {quality_score}")
        
        try:
            # 提取概率
            extractor = ProbabilityExtractor(model_id)
            probs_list, tokens = extractor.extract(sentence)
            
            # 编码
            encoder = UltraArithmeticEncoder(block_size=block_size)
            compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
            
            # 解码
            decoder = UltraArithmeticDecoder(block_size=block_size)
            decoded = decoder.decode(compressed, probs_list, len(tokens))
            
            # 验证
            is_correct = (tokens == decoded)
            
            # 统计
            original_bytes = len(sentence.encode('utf-8'))
            original_bits = original_bytes * 8
            compressed_bits = len(compressed) * 8
            
            total_cross_entropy = sum(-np.log2(probs[token] + 1e-10) 
                                      for token, probs in zip(tokens, probs_list))
            theoretical_bits = int(np.ceil(total_cross_entropy))
            
            # 传统压缩对比
            import gzip, bz2
            gzip_size = len(gzip.compress(sentence.encode('utf-8')))
            bz2_size = len(bz2.compress(sentence.encode('utf-8')))
            
            compression_ratio = original_bytes / (compressed_bits / 8)
            vs_gzip = gzip_size / (compressed_bits / 8)
            vs_bz2 = bz2_size / (compressed_bits / 8)
            efficiency = (theoretical_bits / compressed_bits) * 100
            
            result = {
                'sentence': sentence,
                'token_count': token_count,
                'quality_score': quality_score,
                'success': is_correct,
                'original_bytes': original_bytes,
                'compressed_bytes': compressed_bits / 8,
                'compression_ratio': compression_ratio,
                'vs_gzip': vs_gzip,
                'vs_bz2': vs_bz2,
                'efficiency': efficiency,
                'theoretical_bits': theoretical_bits,
                'actual_bits': compressed_bits
            }
            
            results.append(result)
            
            if is_correct:
                success_count += 1
                status = "OK"
            else:
                status = "FAIL"
            
            print(f"[{status}] {token_count}T, {compression_ratio:.2f}x - '{sentence[:50]}{'...' if len(sentence) > 50 else ''}'")
            
        except Exception as e:
            print(f"[ERROR] 处理失败: {e}")
            result = {
                'sentence': sentence,
                'token_count': token_count,
                'quality_score': quality_score,
                'success': False,
                'error': str(e)
            }
            results.append(result)
    
    # 生成报告
    print("\n" + "="*80)
    print("SNLI压缩测试结果")
    print("="*80)
    
    successful_results = [r for r in results if r.get('success', False)]
    failed_results = [r for r in results if not r.get('success', False)]
    
    print(f"\n【整体结果】")
    print(f"  总测试数: {len(results)}")
    print(f"  成功: {success_count} ({success_count/len(results)*100:.1f}%)")
    print(f"  失败: {len(results)-success_count} ({(len(results)-success_count)/len(results)*100:.1f}%)")
    
    if successful_results:
        avg_compression = np.mean([r['compression_ratio'] for r in successful_results])
        avg_vs_gzip = np.mean([r['vs_gzip'] for r in successful_results])
        avg_vs_bz2 = np.mean([r['vs_bz2'] for r in successful_results])
        avg_efficiency = np.mean([r['efficiency'] for r in successful_results])
        avg_tokens = np.mean([r['token_count'] for r in successful_results])
        
        print(f"\n【成功案例统计】")
        print(f"  平均Token数: {avg_tokens:.1f}")
        print(f"  平均压缩率: {avg_compression:.2f}x")
        print(f"  vs. gzip: {avg_vs_gzip:.2f}x 更好")
        print(f"  vs. bz2: {avg_vs_bz2:.2f}x 更好")
        print(f"  编码效率: {avg_efficiency:.1f}%")
        
        # 按token数量统计
        token_stats = {}
        for r in successful_results:
            tc = r['token_count']
            if tc not in token_stats:
                token_stats[tc] = []
            token_stats[tc].append(r['compression_ratio'])
        
        print(f"\n【按Token数量统计】")
        for tokens in sorted(token_stats.keys()):
            ratios = token_stats[tokens]
            print(f"  {tokens} tokens: {len(ratios)}个测试, 平均压缩率 {np.mean(ratios):.2f}x")
    
    if failed_results:
        print(f"\n【失败案例】 ({len(failed_results)}个)")
        for r in failed_results:
            print(f"  - '{r['sentence'][:50]}{'...' if len(r['sentence']) > 50 else ''}' ({r['token_count']} tokens)")
    
    # 保存结果
    output_file = Path("experiments/01_baseline/snli_compression_results.json")
    output_file.parent.mkdir(exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'test_config': {
                'model_id': model_id,
                'block_size': block_size,
                'test_count': test_count
            },
            'summary': {
                'total_tests': len(results),
                'successful_tests': success_count,
                'success_rate': success_count / len(results) * 100,
                'avg_compression_ratio': np.mean([r['compression_ratio'] for r in successful_results]) if successful_results else 0,
                'avg_efficiency': np.mean([r['efficiency'] for r in successful_results]) if successful_results else 0
            },
            'results': results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存: {output_file}")
    
    # 最终结论
    print(f"\n【最终结论】")
    if success_count / len(results) >= 0.8:
        print("  ✅ 成功率≥80%，系统表现优秀")
    elif success_count / len(results) >= 0.6:
        print("  ⚠️  成功率60-80%，系统表现良好")
    else:
        print("  ❌ 成功率<60%，需要优化")
    
    if successful_results:
        avg_comp = np.mean([r['compression_ratio'] for r in successful_results])
        if avg_comp >= 3.0:
            print(f"  ✅ 平均压缩率{avg_comp:.2f}x，压缩效果优秀")
        elif avg_comp >= 2.0:
            print(f"  ⚠️  平均压缩率{avg_comp:.2f}x，压缩效果良好")
        else:
            print(f"  ❌ 平均压缩率{avg_comp:.2f}x，压缩效果一般")

if __name__ == "__main__":
    test_snli_sentences()









