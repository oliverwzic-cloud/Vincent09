#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""详细调试"""

import sys
import io
sys.path.append(".")

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.models.probability_extractor import ProbabilityExtractor
import numpy as np
from decimal import Decimal, getcontext

getcontext().prec = 60

text = "The quick brown fox jumps high."

# 提取概率
extractor = ProbabilityExtractor("gpt2")
probs_list, tokens = extractor.extract(text)

print(f"Tokens: {tokens}")
print(f"\n编码过程:")

# 手动编码
low = Decimal('0')
high = Decimal('1')

for i, (symbol, probs) in enumerate(zip(tokens, probs_list)):
    probs = probs / np.sum(probs)
    cdf_np = np.concatenate([[0], np.cumsum(probs)])
    cdf_np[-1] = 1.0
    cdf = [Decimal(str(float(x))) for x in cdf_np]
    
    symbol_low = cdf[symbol]
    symbol_high = cdf[symbol + 1]
    
    range_size = high - low
    new_high = low + range_size * symbol_high
    new_low = low + range_size * symbol_low
    
    print(f"\n步骤 {i}: Token {symbol}")
    print(f"  CDF[{symbol}] = {symbol_low}")
    print(f"  CDF[{symbol+1}] = {symbol_high}")
    print(f"  Range: [{low}, {high})")
    print(f"  New Range: [{new_low}, {new_high})")
    
    high = new_high
    low = new_low

value = (low + high) / Decimal('2')
print(f"\n最终编码值: {value}")

# 手动解码
import struct
value_bytes = struct.pack('d', float(value))
value_recovered = struct.unpack('d', value_bytes)[0]
value_dec = Decimal(repr(value_recovered))

print(f"\n解码过程:")
print(f"存储后恢复的值: {value_dec}")

low = Decimal('0')
high = Decimal('1')

for i, probs in enumerate(probs_list):
    probs = probs / np.sum(probs)
    cdf_np = np.concatenate([[0], np.cumsum(probs)])
    cdf_np[-1] = 1.0
    cdf = [Decimal(str(float(x))) for x in cdf_np]
    
    range_size = high - low
    scaled_value = (value_dec - low) / range_size
    
    print(f"\n步骤 {i}:")
    print(f"  Scaled value: {scaled_value}")
    print(f"  Expected token: {tokens[i]}")
    
    # 查找符号
    found_symbol = None
    for j in range(len(cdf) - 1):
        if cdf[j] <= scaled_value < cdf[j + 1]:
            found_symbol = j
            break
    
    if found_symbol is None:
        # 检查是否是最后一个
        if scaled_value >= cdf[-2]:
            found_symbol = len(cdf) - 2
    
    print(f"  Found symbol: {found_symbol}")
    
    if i == 5:  # 最后一个token
        print(f"  CDF around expected token {tokens[i]}:")
        print(f"    CDF[10] = {cdf[10]}")
        print(f"    CDF[11] = {cdf[11]}")
        print(f"    CDF[12] = {cdf[12]}")
        print(f"    CDF[13] = {cdf[13]}")
        print(f"    CDF[14] = {cdf[14]}")
        print(f"    Prob[11] = {probs[11]}")
        print(f"    Prob[13] = {probs[13]}")
    
    # 更新区间
    if found_symbol is not None:
        symbol_low = cdf[found_symbol]
        symbol_high = cdf[found_symbol + 1]
        high = low + range_size * symbol_high
        low = low + range_size * symbol_low












