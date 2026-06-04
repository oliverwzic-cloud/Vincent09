"""
高精度算术编码器
使用Python的decimal模块实现任意精度的算术编码
能够在块大小15的情况下处理10+个tokens
"""

import numpy as np
from typing import List, Tuple
from decimal import Decimal, getcontext
import struct
import json

# 设置高精度（50位有效数字，远超float64的16位）
getcontext().prec = 50


class HighPrecisionACEncoder:
    """
    高精度算术编码器
    使用Decimal类型避免精度损失
    """
    
    def __init__(self):
        """初始化高精度编码器"""
        pass
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> str:
        """
        编码符号序列（返回高精度字符串）
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码值的字符串表示（高精度）
        """
        # 使用Decimal高精度运算
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for symbol, probs in zip(symbols, probs_list):
            # 计算CDF（转为Decimal）
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 转换为Decimal类型
            symbol_low = Decimal(str(cdf[symbol]))
            symbol_high = Decimal(str(cdf[symbol + 1]))
            
            # 更新区间
            range_size = high - low
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        # 返回区间中点的字符串表示
        value = (low + high) / Decimal('2.0')
        return str(value)
    
    def decode(self, value_str: str, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码
        
        Args:
            value_str: 编码值的字符串
            probs_list: 概率分布列表
            num_symbols: 符号数量
            
        Returns:
            解码的符号序列
        """
        # 转换为Decimal
        value = Decimal(value_str)
        
        symbols = []
        low = Decimal('0.0')
        high = Decimal('1.0')
        
        for probs in probs_list[:num_symbols]:
            # 计算CDF
            probs = probs / np.sum(probs)
            cdf = np.concatenate([[0], np.cumsum(probs)])
            
            # 归一化到当前区间
            range_size = high - low
            scaled_value = (value - low) / range_size
            
            # 找到对应的符号（转回float进行比较）
            scaled_float = float(scaled_value)
            symbol = np.searchsorted(cdf, scaled_float, side='right') - 1
            symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            # 更新区间（使用Decimal）
            symbol_low = Decimal(str(cdf[symbol]))
            symbol_high = Decimal(str(cdf[symbol + 1]))
            
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        return symbols


class ImprovedBlockEncoder:
    """
    改进的分块编码器
    使用高精度算术编码
    """
    
    def __init__(self, block_size=15):
        """
        Args:
            block_size: 块大小
        """
        self.block_size = block_size
        self.encoder = HighPrecisionACEncoder()
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, List[int]]:
        """
        分块编码
        
        Returns:
            (编码数据, 块大小列表)
        """
        all_values = []  # 存储每块的编码值（字符串）
        block_sizes = []
        
        # 分块
        for i in range(0, len(symbols), self.block_size):
            end = min(i + self.block_size, len(symbols))
            block_symbols = symbols[i:end]
            block_probs = probs_list[i:end]
            
            # 高精度编码这一块
            value_str = self.encoder.encode(block_symbols, block_probs)
            all_values.append(value_str)
            block_sizes.append(len(block_symbols))
        
        # 序列化所有数据
        # 格式: JSON字符串包含所有编码值和块信息
        data_dict = {
            'values': all_values,
            'block_sizes': block_sizes,
            'num_blocks': len(all_values)
        }
        
        # 转换为字节
        json_str = json.dumps(data_dict)
        data_bytes = json_str.encode('utf-8')
        
        return data_bytes, block_sizes
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        分块解码
        """
        # 从字节解析JSON
        json_str = data.decode('utf-8')
        data_dict = json.loads(json_str)
        
        all_values = data_dict['values']
        block_sizes = data_dict['block_sizes']
        
        # 解码每一块
        all_symbols = []
        probs_offset = 0
        
        for value_str, block_size in zip(all_values, block_sizes):
            # 获取对应的概率
            block_probs = probs_list[probs_offset:probs_offset+block_size]
            
            # 高精度解码
            block_symbols = self.encoder.decode(value_str, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


class OptimizedArithmeticEncoder:
    """优化的算术编码器（用于实际应用）"""
    
    def __init__(self, block_size=15):
        """
        Args:
            block_size: 块大小，推荐15
        """
        self.encoder = ImprovedBlockEncoder(block_size=block_size)
        self.block_size = block_size
    
    def encode(self, tokens: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码"""
        data, _ = self.encoder.encode(tokens, probs_list)
        return data
    
    def encode_with_metadata(self, tokens: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        """编码并返回元数据"""
        data, block_sizes = self.encoder.encode(tokens, probs_list)
        
        metadata = {
            'num_tokens': len(tokens),
            'compressed_size': len(data),
            'num_blocks': len(block_sizes),
            'block_sizes': block_sizes,
            'block_size_setting': self.block_size
        }
        
        return data, metadata


class OptimizedArithmeticDecoder:
    """优化的算术解码器"""
    
    def __init__(self, block_size=15):
        self.encoder = ImprovedBlockEncoder(block_size=block_size)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        """解码"""
        return self.encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing High Precision Arithmetic Coder...")
    
    # 测试不同长度的序列
    for num_tokens in [5, 7, 10, 12, 15]:
        print(f"\n--- Testing {num_tokens} tokens ---")
        
        np.random.seed(42)
        tokens = list(range(num_tokens))
        probs_list = []
        
        for i in range(num_tokens):
            probs = np.random.dirichlet(np.ones(100))
            probs[tokens[i]] = max(probs[tokens[i]], 0.05)
            probs = probs / np.sum(probs)
            probs_list.append(probs)
        
        # 编码
        encoder = OptimizedArithmeticEncoder(block_size=15)
        compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
        
        print(f"  Compressed: {len(compressed)} bytes")
        print(f"  Blocks: {metadata['num_blocks']}")
        
        # 解码
        decoder = OptimizedArithmeticDecoder(block_size=15)
        decoded = decoder.decode(compressed, probs_list, num_tokens)
        
        # 验证
        is_correct = (tokens == decoded)
        print(f"  Correct: {is_correct}")
        
        if not is_correct:
            errors = sum(1 for a, b in zip(tokens, decoded) if a != b)
            print(f"  Accuracy: {100*(1-errors/num_tokens):.1f}%")


