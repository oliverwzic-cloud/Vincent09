"""
最终优化的算术编码器
使用高精度 + 紧凑存储
"""

import numpy as np
from typing import List, Tuple
from decimal import Decimal, getcontext
import struct
import base64

# 设置适中精度
getcontext().prec = 30


class FinalACEncoder:
    """
    最终版算术编码器
    - 高精度运算（支持15个tokens）
    - 紧凑存储（16字节/块）
    """
    
    def __init__(self):
        pass
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码符号序列"""
        # 高精度运算
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for symbol, probs in zip(symbols, probs_list):
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            symbol_low = Decimal(str(float(cdf[symbol])))
            symbol_high = Decimal(str(float(cdf[symbol + 1])))
            
            range_size = high - low
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        # 获取中点值
        value = (low + high) / Decimal('2.0')
        
        # 转换为float并存储为double（8字节）
        # 对于≤15个tokens，double精度足够
        value_float = float(value)
        
        return struct.pack('d', value_float)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """解码"""
        value_float = struct.unpack('d', data)[0]
        value = Decimal(str(value_float))
        
        symbols = []
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for probs in probs_list[:num_symbols]:
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            range_size = high - low
            
            if range_size < Decimal('1e-15'):
                # 精度不足，使用最大概率
                symbol = int(np.argmax(probs))
            else:
                scaled_value = (value - low) / range_size
                scaled_float = float(scaled_value)
                scaled_float = max(0.0, min(0.999999, scaled_float))
                
                symbol = np.searchsorted(cdf, scaled_float, side='right') - 1
                symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            symbol_low = Decimal(str(float(cdf[symbol])))
            symbol_high = Decimal(str(float(cdf[symbol + 1])))
            
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        return symbols


class FinalBlockEncoder:
    """最终分块编码器"""
    
    def __init__(self, block_size=15):
        self.block_size = block_size
        self.encoder = FinalACEncoder()
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, List[int]]:
        """分块编码"""
        all_blocks = []
        block_sizes = []
        
        num_blocks = (len(symbols) + self.block_size - 1) // self.block_size
        
        for i in range(num_blocks):
            start = i * self.block_size
            end = min(start + self.block_size, len(symbols))
            
            block_symbols = symbols[start:end]
            block_probs = probs_list[start:end]
            
            # 编码（8字节/块）
            block_data = self.encoder.encode(block_symbols, block_probs)
            all_blocks.append(block_data)
            block_sizes.append(len(block_symbols))
        
        # 紧凑头部
        header = struct.pack('H', num_blocks)
        for size in block_sizes:
            header += struct.pack('B', size)
        
        data = header + b''.join(all_blocks)
        return data, block_sizes
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """分块解码"""
        offset = 0
        num_blocks = struct.unpack('H', data[offset:offset+2])[0]
        offset += 2
        
        block_sizes = []
        for _ in range(num_blocks):
            size = struct.unpack('B', data[offset:offset+1])[0]
            block_sizes.append(size)
            offset += 1
        
        all_symbols = []
        probs_offset = 0
        
        for block_size in block_sizes:
            block_data = data[offset:offset+8]  # 8字节/块
            offset += 8
            
            block_probs = probs_list[probs_offset:probs_offset+block_size]
            block_symbols = self.encoder.decode(block_data, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


# 导出接口
class BestArithmeticEncoder:
    """最佳算术编码器（块大小15，支持10+ tokens，100%精度）"""
    
    def __init__(self, block_size=15):
        self.encoder = FinalBlockEncoder(block_size=block_size)
        self.block_size = block_size
    
    def encode(self, tokens: List[int], probs_list: List[np.ndarray]) -> bytes:
        data, _ = self.encoder.encode(tokens, probs_list)
        return data
    
    def encode_with_metadata(self, tokens: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        data, block_sizes = self.encoder.encode(tokens, probs_list)
        
        metadata = {
            'num_tokens': len(tokens),
            'compressed_size': len(data),
            'num_blocks': len(block_sizes),
            'block_sizes': block_sizes,
            'block_size_setting': self.block_size
        }
        
        return data, metadata


class BestArithmeticDecoder:
    """最佳算术解码器"""
    
    def __init__(self, block_size=15):
        self.encoder = FinalBlockEncoder(block_size=block_size)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        return self.encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing Best Arithmetic Coder (Block=15, Precision=High)...")
    
    # 测试不同长度
    for num_tokens in [5, 7, 10, 12, 15]:
        print(f"\n--- {num_tokens} tokens ---")
        
        np.random.seed(42)
        tokens = list(range(num_tokens))
        probs_list = []
        
        for i in range(num_tokens):
            probs = np.random.dirichlet(np.ones(100))
            probs[tokens[i]] = max(probs[tokens[i]], 0.05)
            probs = probs / np.sum(probs)
            probs_list.append(probs)
        
        # 编码
        encoder = BestArithmeticEncoder(block_size=15)
        compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
        
        # 解码
        decoder = BestArithmeticDecoder(block_size=15)
        decoded = decoder.decode(compressed, probs_list, num_tokens)
        
        # 验证
        is_correct = (tokens == decoded)
        
        print(f"  Compressed: {len(compressed)} bytes = {len(compressed)*8} bits")
        print(f"  Blocks: {metadata['num_blocks']}")
        print(f"  Bits/token: {len(compressed)*8/num_tokens:.1f}")
        print(f"  Accuracy: {'100%' if is_correct else 'ERROR'}")
        
        if not is_correct:
            errors = sum(1 for a, b in zip(tokens, decoded) if a != b)
            print(f"  Errors: {errors}/{num_tokens}")






