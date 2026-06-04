#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试测试 - 找出失败原因
"""

import sys
import io
sys.path.append(".")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.models.probability_extractor import ProbabilityExtractor
from src.compression.ultra_precise_ac import UltraArithmeticEncoder, UltraArithmeticDecoder

# 测试失败的案例
text = "The quick brown fox jumps high."

print(f"Testing: '{text}'")

# 提取概率
extractor = ProbabilityExtractor("gpt2")
probs_list, tokens = extractor.extract(text)

token_texts = [extractor.tokenizer.decode([t]) for t in tokens]
print(f"\nTokens ({len(tokens)}): {token_texts}")
print(f"Token IDs: {tokens}")

# 编码
encoder = UltraArithmeticEncoder(block_size=15)
compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)

print(f"\nCompressed: {len(compressed)} bytes")
print(f"Blocks: {metadata['num_blocks']}")

# 解码
decoder = UltraArithmeticDecoder(block_size=15)
decoded = decoder.decode(compressed, probs_list, len(tokens))

decoded_texts = [extractor.tokenizer.decode([t]) for t in decoded]
print(f"\nDecoded tokens: {decoded_texts}")
print(f"Decoded IDs: {decoded}")

# 对比
print(f"\n对比:")
for i, (orig, dec, orig_t, dec_t) in enumerate(zip(tokens, decoded, token_texts, decoded_texts)):
    match = "OK" if orig == dec else "FAIL"
    print(f"  [{match}] {i}: {orig}('{orig_t}') vs {dec}('{dec_t}')")

is_correct = (tokens == decoded)
print(f"\n最终结果: {'100% correct' if is_correct else 'FAILED'}")












