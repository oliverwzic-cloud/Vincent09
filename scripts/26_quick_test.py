#!/usr/bin/env python3
"""
快速测试修复后的压缩逻辑
"""

import sys
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

def test_single_sentence():
    """测试单个句子的压缩"""
    print("="*60)
    print("Quick Test: Single Sentence Compression")
    print("="*60)
    
    try:
        # 导入修复后的函数
        import importlib.util
        spec = importlib.util.spec_from_file_location("compression_test", "scripts/24_compression_test.py")
        compression_test = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compression_test)
        
        load_fine_tuned_model = compression_test.load_fine_tuned_model
        compress_text = compression_test.compress_text
        
        # 加载模型
        print("Loading model...")
        model, tokenizer = load_fine_tuned_model()
        if not model or not tokenizer:
            print("Failed to load model")
            return
        
        # 测试单个句子
        test_sentence = "The church has cracks in the ceiling."
        print(f"\nTesting: '{test_sentence}'")
        
        # 运行压缩
        result = compress_text(model, tokenizer, test_sentence)
        
        if result:
            print(f"\nCompression successful!")
            print(f"Original: {result['original_size_bytes']} bytes")
            print(f"Compressed: {result['compressed_size_bytes']:.2f} bytes")
            print(f"Ratio: {result['compression_ratio']:.4f}")
        else:
            print("Compression failed")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_single_sentence()
