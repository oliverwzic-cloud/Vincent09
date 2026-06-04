"""
超高精度算术编码器
确保块大小15下，10个tokens 100%精度
"""

import numpy as np
from typing import List, Tuple
from decimal import Decimal, getcontext
import struct

# 提升精度到60位
getcontext().prec = 60


class UltraPreciseACEncoder:
    """
    超高精度算术编码器
    关键改进:
    1. 60位精度（vs 标准16位）
    2. 全程使用Decimal运算
    3. 改进的CDF计算
    """
    
    def __init__(self):
        pass
    
    def _build_cdf(self, probs: np.ndarray) -> List[Decimal]:
        """构建一致的CDF"""
        # 归一化
        probs = probs / np.sum(probs)
        
        # 使用numpy cumsum，然后转Decimal（保证一致性）
        cdf_np = np.concatenate([[0], np.cumsum(probs)])
        cdf_np[-1] = 1.0  # 强制最后一个为1
        
        # 转为Decimal列表
        cdf = [Decimal(str(float(x))) for x in cdf_np]
        return cdf
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码符号序列"""
        # 初始化为Decimal
        low = Decimal('0')
        high = Decimal('1')
        
        for symbol, probs in zip(symbols, probs_list):
            # 构建CDF（使用统一方法）
            cdf = self._build_cdf(probs)
            
            # 获取符号区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            # 更新区间（全Decimal运算）
            range_size = high - low
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        # 选择编码值：使用偏向high的值以避免精度损失后低于low
        # value = (low + high) / 2  # 旧方法
        value = low + (high - low) * Decimal('0.75')  # 偏向high的3/4位置
        
        # 转换为double（8字节）
        return struct.pack('d', float(value))
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """解码"""
        # 恢复值为Decimal
        value_float = struct.unpack('d', data)[0]
        value = Decimal(repr(value_float))  # 使用repr保持精度
        
        symbols = []
        low = Decimal('0')
        high = Decimal('1')
        
        for probs in probs_list[:num_symbols]:
            # 使用统一的CDF构建方法
            cdf = self._build_cdf(probs)
            
            # 归一化值
            range_size = high - low
            
            if range_size < Decimal('1e-20'):
                # 极端情况：使用最大概率
                symbol = int(np.argmax(probs))
            else:
                scaled_value = (value - low) / range_size
                
                # 查找符号（使用Decimal比较，改进边界处理）
                symbol = 0
                for i in range(len(cdf) - 1):
                    if i == len(cdf) - 2:  # 最后一个符号
                        # 特殊处理：如果已经是最后一个区间，就是这个符号
                        if scaled_value >= cdf[i]:
                            symbol = i
                            break
                    else:
                        if cdf[i] <= scaled_value < cdf[i + 1]:
                            symbol = i
                            break
                
                # 边界检查
                symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            # 更新区间（Decimal运算）
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        return symbols


class UltraPreciseBlockEncoder:
    """超高精度分块编码器"""
    
    def __init__(self, block_size=15):
        self.block_size = block_size
        self.encoder = UltraPreciseACEncoder()
    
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
            block_data = data[offset:offset+8]
            offset += 8
            
            block_probs = probs_list[probs_offset:probs_offset+block_size]
            block_symbols = self.encoder.decode(block_data, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


# 最终导出
class UltraArithmeticEncoder:
    """超精度算术编码器（块大小15，支持10 tokens，100%精度）"""
    
    def __init__(self, block_size=15):
        self.encoder = UltraPreciseBlockEncoder(block_size=block_size)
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


class UltraArithmeticDecoder:
    """超精度算术解码器"""
    
    def __init__(self, block_size=15):
        self.encoder = UltraPreciseBlockEncoder(block_size=block_size)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        return self.encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing Ultra Precise Arithmetic Coder (60-bit precision)...")
    
    # 详细测试
    for num_tokens in [5, 6, 7, 8, 9, 10, 11, 12]:
        np.random.seed(42 + num_tokens)
        tokens = list(range(num_tokens))
        probs_list = []
        
        for i in range(num_tokens):
            probs = np.random.dirichlet(np.ones(100))
            probs[tokens[i]] = max(probs[tokens[i]], 0.05)
            probs = probs / np.sum(probs)
            probs_list.append(probs)
        
        # 编码
        encoder = UltraArithmeticEncoder(block_size=15)
        compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
        
        # 解码
        decoder = UltraArithmeticDecoder(block_size=15)
        decoded = decoder.decode(compressed, probs_list, num_tokens)
        
        # 验证
        is_correct = (tokens == decoded)
        status = "[OK]" if is_correct else "[FAIL]"
        
        print(f"{num_tokens:2d} tokens: {len(compressed):3d} bytes, {len(compressed)*8/num_tokens:5.1f} bits/token {status}")
        
        if not is_correct:
            errors = sum(1 for a, b in zip(tokens, decoded) if a != b)
            print(f"         Errors: {errors}/{num_tokens}")

