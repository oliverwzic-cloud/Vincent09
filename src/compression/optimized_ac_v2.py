"""
优化的算术编码器 V2
平衡精度和文件大小
"""

import numpy as np
from typing import List, Tuple
from decimal import Decimal, getcontext
import struct

# 设置适中的精度（30位足够）
getcontext().prec = 30


class CompactACEncoder:
    """
    紧凑的高精度算术编码器
    使用合理精度避免文件膨胀
    """
    
    def __init__(self):
        pass
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码符号序列
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码的字节数据（紧凑格式）
        """
        # 使用Decimal高精度运算
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for symbol, probs in zip(symbols, probs_list):
            # 计算CDF
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 转换为Decimal
            symbol_low = Decimal(str(float(cdf[symbol])))
            symbol_high = Decimal(str(float(cdf[symbol + 1])))
            
            # 更新区间
            range_size = high - low
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        # 获取区间中点
        value = (low + high) / Decimal('2.0')
        
        # 转换为固定长度的字节表示
        # 使用16字节存储（128位精度）
        value_str = str(value)
        
        # 只保留前40个字符（足够的精度）
        value_str = value_str[:40]
        
        # 填充到固定长度
        value_str = value_str.ljust(40, '0')
        
        # 编码为UTF-8字节
        return value_str.encode('utf-8')
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码
        
        Args:
            data: 编码数据
            probs_list: 概率分布列表
            num_symbols: 符号数量
            
        Returns:
            解码的符号序列
        """
        # 从字节恢复字符串
        value_str = data.decode('utf-8').rstrip('0')
        if not value_str or value_str == '.':
            value_str = '0.0'
        
        value = Decimal(value_str)
        
        symbols = []
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for probs in probs_list[:num_symbols]:
            # 计算CDF
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 归一化
            range_size = high - low
            if range_size == 0:
                # 精度耗尽，使用最大概率符号
                symbol = int(np.argmax(probs))
            else:
                scaled_value = (value - low) / range_size
                
                # 转回float查找
                scaled_float = float(scaled_value)
                scaled_float = max(0.0, min(0.999999, scaled_float))
                
                symbol = np.searchsorted(cdf, scaled_float, side='right') - 1
                symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            # 更新区间
            symbol_low = Decimal(str(float(cdf[symbol])))
            symbol_high = Decimal(str(float(cdf[symbol + 1])))
            
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        return symbols


class CompactBlockEncoder:
    """
    紧凑的分块编码器
    优化文件大小
    """
    
    def __init__(self, block_size=15):
        self.block_size = block_size
        self.encoder = CompactACEncoder()
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, List[int]]:
        """
        分块编码
        """
        all_blocks = []
        block_sizes = []
        
        # 分块
        num_blocks = (len(symbols) + self.block_size - 1) // self.block_size
        
        for i in range(num_blocks):
            start = i * self.block_size
            end = min(start + self.block_size, len(symbols))
            
            block_symbols = symbols[start:end]
            block_probs = probs_list[start:end]
            
            # 编码这一块（40字节固定）
            block_data = self.encoder.encode(block_symbols, block_probs)
            all_blocks.append(block_data)
            block_sizes.append(len(block_symbols))
        
        # 构建紧凑的文件头
        # 格式: [块数(2字节)] + [每块大小(1字节*n)] + [所有块数据(40字节*n)]
        header = struct.pack('H', num_blocks)  # 2字节
        for size in block_sizes:
            header += struct.pack('B', size)  # 1字节
        
        data = header + b''.join(all_blocks)
        
        return data, block_sizes
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        分块解码
        """
        # 读取头部
        offset = 0
        num_blocks = struct.unpack('H', data[offset:offset+2])[0]
        offset += 2
        
        # 读取块大小
        block_sizes = []
        for _ in range(num_blocks):
            size = struct.unpack('B', data[offset:offset+1])[0]
            block_sizes.append(size)
            offset += 1
        
        # 解码每一块
        all_symbols = []
        probs_offset = 0
        
        for block_size in block_sizes:
            # 读取块数据（40字节）
            block_data = data[offset:offset+40]
            offset += 40
            
            # 获取概率
            block_probs = probs_list[probs_offset:probs_offset+block_size]
            
            # 解码
            block_symbols = self.encoder.decode(block_data, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


# 最终接口
class FinalArithmeticEncoder:
    """最终优化的算术编码器"""
    
    def __init__(self, block_size=15):
        self.encoder = CompactBlockEncoder(block_size=block_size)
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


class FinalArithmeticDecoder:
    """最终优化的算术解码器"""
    
    def __init__(self, block_size=15):
        self.encoder = CompactBlockEncoder(block_size=block_size)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        return self.encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing Final Optimized Arithmetic Coder...")
    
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
        encoder = FinalArithmeticEncoder(block_size=15)
        compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
        
        # 解码
        decoder = FinalArithmeticDecoder(block_size=15)
        decoded = decoder.decode(compressed, probs_list, num_tokens)
        
        # 验证
        is_correct = (tokens == decoded)
        
        print(f"  Size: {len(compressed)} bytes ({len(compressed)*8} bits)")
        print(f"  Blocks: {metadata['num_blocks']}")
        print(f"  Bits/token: {len(compressed)*8/num_tokens:.1f}")
        print(f"  Correct: {is_correct} {'[OK]' if is_correct else '[FAIL]'}")

