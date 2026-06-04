"""
简化但可靠的算术编码实现
专门针对基于语言模型的文本压缩
使用固定精度避免溢出
"""

import numpy as np
from typing import List, Tuple
import struct


class SimpleACEncoder:
    """
    简化的算术编码器
    使用64位精度，适合中等长度文本（20-50 tokens）
    """
    
    def __init__(self, precision_bits=32):
        """
        Args:
            precision_bits: 精度位数，32或64
        """
        self.precision_bits = min(precision_bits, 53)  # float64最多53位精度
        self.MAX = (1 << self.precision_bits) - 1
        
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码符号序列
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码后的字节
        """
        # 转换为浮点算术编码
        low = 0.0
        high = 1.0
        
        for symbol, probs in zip(symbols, probs_list):
            # 计算CDF
            probs = probs / np.sum(probs)  # 归一化
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 获取符号区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            # 更新区间
            range_size = high - low
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        # 选择区间中点
        value = (low + high) / 2.0
        
        # 转换为字节（使用double）
        data = struct.pack('d', value)
        
        return data
    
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
        # 从字节恢复值
        value = struct.unpack('d', data)[0]
        
        symbols = []
        low = 0.0
        high = 1.0
        
        for probs in probs_list[:num_symbols]:
            # 计算CDF
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 将值归一化到当前区间
            range_size = high - low
            scaled_value = (value - low) / range_size
            
            # 找到对应的符号
            symbol = np.searchsorted(cdf, scaled_value, side='right') - 1
            symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            # 更新区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        return symbols


class BlockACEncoder:
    """
    分块算术编码器
    将长序列分成多个块，每块独立编码
    避免精度问题
    """
    
    def __init__(self, block_size=20):
        """
        Args:
            block_size: 每块的token数量
        """
        self.block_size = block_size
        self.encoder = SimpleACEncoder()
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, List[int]]:
        """
        分块编码
        
        Returns:
            (编码数据, 每块大小列表)
        """
        all_blocks = []
        block_sizes = []
        
        # 分块
        for i in range(0, len(symbols), self.block_size):
            end = min(i + self.block_size, len(symbols))
            block_symbols = symbols[i:end]
            block_probs = probs_list[i:end]
            
            # 编码这一块
            block_data = self.encoder.encode(block_symbols, block_probs)
            all_blocks.append(block_data)
            block_sizes.append(len(block_symbols))
        
        # 合并所有块
        # 格式: [块数量(4字节)] + [块大小列表] + [所有块数据]
        num_blocks = len(all_blocks)
        header = struct.pack('I', num_blocks)
        
        for size in block_sizes:
            header += struct.pack('I', size)
        
        data = header + b''.join(all_blocks)
        
        return data, block_sizes
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        分块解码
        """
        # 读取头部
        offset = 0
        num_blocks = struct.unpack('I', data[offset:offset+4])[0]
        offset += 4
        
        block_sizes = []
        for _ in range(num_blocks):
            size = struct.unpack('I', data[offset:offset+4])[0]
            block_sizes.append(size)
            offset += 4
        
        # 解码每一块
        all_symbols = []
        probs_offset = 0
        
        for block_size in block_sizes:
            # 读取这一块的数据（8字节double）
            block_data = data[offset:offset+8]
            offset += 8
            
            # 获取对应的概率
            block_probs = probs_list[probs_offset:probs_offset+block_size]
            
            # 解码
            block_symbols = self.encoder.decode(block_data, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


# 兼容接口
class PracticalArithmeticEncoder:
    """实用的算术编码器"""
    
    def __init__(self):
        self.block_encoder = BlockACEncoder(block_size=15)  # 每块15个token
    
    def encode(self, tokens: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码"""
        data, _ = self.block_encoder.encode(tokens, probs_list)
        return data
    
    def encode_with_metadata(self, tokens: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        """编码并返回元数据"""
        data, block_sizes = self.block_encoder.encode(tokens, probs_list)
        
        metadata = {
            'num_tokens': len(tokens),
            'compressed_size': len(data),
            'num_blocks': len(block_sizes),
            'block_sizes': block_sizes
        }
        
        return data, metadata


class PracticalArithmeticDecoder:
    """实用的算术解码器"""
    
    def __init__(self):
        self.block_encoder = BlockACEncoder(block_size=15)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        """解码"""
        return self.block_encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing Practical Arithmetic Coder...")
    
    # 测试数据
    np.random.seed(42)
    tokens = list(range(30))  # 30个token
    probs_list = []
    
    for i in range(30):
        probs = np.random.dirichlet(np.ones(100))
        probs[tokens[i]] = max(probs[tokens[i]], 0.1)  # 确保实际token有合理概率
        probs = probs / np.sum(probs)
        probs_list.append(probs)
    
    # 编码
    encoder = PracticalArithmeticEncoder()
    compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
    
    print(f"Original: {len(tokens)} tokens")
    print(f"Compressed: {len(compressed)} bytes = {len(compressed)*8} bits")
    print(f"Blocks: {metadata['num_blocks']}")
    print(f"Bits per token: {len(compressed)*8/len(tokens):.2f}")
    
    # 解码
    decoder = PracticalArithmeticDecoder()
    decoded = decoder.decode(compressed, probs_list, len(tokens))
    
    print(f"Decoded: {len(decoded)} tokens")
    print(f"Correct: {tokens == decoded}")
    
    if tokens != decoded:
        for i, (orig, dec) in enumerate(zip(tokens, decoded)):
            if orig != dec:
                print(f"  First error at {i}: {orig} != {dec}")
                break


