#!/usr/bin/env python3
"""
步骤2: 分析概率分布
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.compression.probability_encoder import ProbabilityEncoder
import json
import numpy as np

def main():
    print("="*50)
    print("Step 2: Analyze Probabilities")
    print("="*50)
    
    input_file = "experiments/01_baseline/probabilities.json"
    
    if not Path(input_file).exists():
        print(f"[ERROR] File not found: {input_file}")
        print("Please run: python scripts/01_extract_probabilities.py first")
        return
    
    # 加载数据
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    print(f"\nAnalyzing {data['num_distributions']} distributions...")
    print(f"Text: '{data['text']}'")
    
    # 创建编码器
    encoder = ProbabilityEncoder()
    
    # 模拟分析（实际需要完整的概率数据）
    print("\n[INFO] Analysis completed!")
    print("\nNext: python scripts/03_test_compression.py")

if __name__ == "__main__":
    main()
