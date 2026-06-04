#!/usr/bin/env python3
"""
测试概率提取修复的简单脚本
"""

import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent.parent / "src"))

def test_probability_extraction():
    """测试概率提取逻辑"""
    print("="*80)
    print("Testing Probability Extraction Fix")
    print("="*80)
    
    # 导入修复后的函数
    from scripts.compression_test import extract_probabilities, load_fine_tuned_model
    
    # 加载模型
    print("Loading model...")
    model, tokenizer = load_fine_tuned_model()
    if not model or not tokenizer:
        print("Failed to load model")
        return
    
    # 测试句子
    test_sentence = "The church has cracks in the ceiling."
    print(f"\nTesting sentence: '{test_sentence}'")
    
    # 提取概率
    tokens, token_probs = extract_probabilities(model, tokenizer, test_sentence)
    
    if tokens and token_probs:
        print(f"\nExtracted {len(tokens)} tokens:")
        for i, prob_info in enumerate(token_probs):
            print(f"  {i+1}. '{prob_info['token']}' -> Prob: {prob_info['probability']:.6f}")
        
        # 计算信息量
        import math
        total_info = 0
        for prob_info in token_probs:
            if prob_info['probability'] > 0:
                info = -math.log2(prob_info['probability'])
                total_info += info
                print(f"    Info: {info:.2f} bits")
        
        print(f"\nTotal information: {total_info:.2f} bits")
        print(f"Compression potential: {total_info/8:.2f} bytes")
    else:
        print("Failed to extract probabilities")

if __name__ == "__main__":
    test_probability_extraction()




