#!/usr/bin/env python3
"""
步骤1: 从预训练模型提取概率分布
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.probability_extractor import ProbabilityExtractor
import json

def main():
    print("="*50)
    print("Step 1: Extract Probabilities")
    print("="*50)
    
    # 配置
    model_id = "gpt2"
    input_file = "data/raw/sample.txt"
    output_file = "experiments/01_baseline/probabilities.json"
    
    # 创建示例数据
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    if not Path(input_file).exists():
        with open(input_file, 'w', encoding='utf-8') as f:
            f.write("Hello world! This is a test.")
        print(f"Created sample file: {input_file}")
    
    # 读取文本
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"\nInput text: '{text}'")
    print(f"Using model: {model_id}")
    
    # 提取概率
    print("\nExtracting probabilities...")
    extractor = ProbabilityExtractor(model_id)
    probs_list, targets = extractor.extract(text)
    
    print(f"Extracted {len(probs_list)} probability distributions")
    
    # 保存结果（包含详细概率）
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    # 获取tokenizer以显示token文本
    tokens = extractor.tokenizer.encode(text)
    token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
    
    # 为每个预测保存top-k概率
    detailed_predictions = []
    for i, (probs, target) in enumerate(zip(probs_list, targets)):
        # 获取top 5概率最高的token
        top_k = 5
        top_indices = probs.argsort()[-top_k:][::-1]
        top_probs = probs[top_indices]
        top_tokens = [extractor.tokenizer.decode([idx]) for idx in top_indices]
        
        prediction = {
            'step': i + 1,
            'context': token_texts[:i+1],
            'target_token_id': int(target),
            'target_token': extractor.tokenizer.decode([target]),
            'target_probability': float(probs[target]),
            'top_predictions': [
                {
                    'token': tok,
                    'token_id': int(idx),
                    'probability': float(prob)
                }
                for tok, idx, prob in zip(top_tokens, top_indices, top_probs)
            ]
        }
        detailed_predictions.append(prediction)
    
    data = {
        'text': text,
        'model_id': model_id,
        'tokens': tokens,
        'token_texts': token_texts,
        'num_distributions': len(probs_list),
        'predictions': detailed_predictions
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved results to: {output_file}")
    
    # 打印摘要
    print("\n" + "="*60)
    print("Prediction Summary:")
    print("="*60)
    for pred in detailed_predictions:
        print(f"\nStep {pred['step']}: Given context {pred['context']}")
        print(f"  -> Actual next token: '{pred['target_token']}' (probability: {pred['target_probability']:.4f})")
        print(f"  -> Top 3 predictions:")
        for j, top in enumerate(pred['top_predictions'][:3], 1):
            marker = "[*]" if top['token'] == pred['target_token'] else "   "
            print(f"     {marker} {j}. '{top['token']}' - {top['probability']:.4f} ({top['probability']*100:.2f}%)")
    
    print("\n[SUCCESS] Step 1 completed!")
    print("\nNext: python scripts/02_analyze_probabilities.py")

if __name__ == "__main__":
    main()
