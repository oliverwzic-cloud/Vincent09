"""
Range Coder: 稳定的范围编码实现
基于经典的范围编码算法，使用整数运算避免精度问题
"""

import numpy as np
from typing import List, Tuple
import struct


class RangeCoder:
    """
    范围编码器 - 算术编码的实际实现
    使用32位整数运算，可以处理任意长度的序列
    """
    
    def __init__(self):
        # 使用32位范围
        self.CODE_VALUE_BITS = 32
        self.TOP_VALUE = (1 << self.CODE_VALUE_BITS) - 1
        self.FIRST_QTR = (self.TOP_VALUE // 4) + 1
        self.HALF = 2 * self.FIRST_QTR
        self.THIRD_QTR = 3 * self.FIRST_QTR
        
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码符号序列
        
        Args:
            symbols: 符号(token)序列
            probs_list: 每个位置的概率分布
            
        Returns:
            编码后的字节流
        """
        if len(symbols) != len(probs_list):
            raise ValueError("symbols和probs_list长度必须相同")
        
        # 初始化
        low = 0
        high = self.TOP_VALUE
        pending_bits = 0
        output_bits = []
        
        # 逐个编码
        for symbol, probs in zip(symbols, probs_list):
            # 获取累积概率
            cdf = self._compute_cdf(probs)
            
            # 获取符号的概率区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            # 更新范围
            range_size = high - low + 1
            high = low + (range_size * symbol_high // 65536) - 1
            low = low + (range_size * symbol_low // 65536)
            
            # 输出确定的比特
            while True:
                if high < self.HALF:
                    # 输出0
                    output_bits.append(0)
                    while pending_bits > 0:
                        output_bits.append(1)
                        pending_bits -= 1
                elif low >= self.HALF:
                    # 输出1
                    output_bits.append(1)
                    while pending_bits > 0:
                        output_bits.append(0)
                        pending_bits -= 1
                    low -= self.HALF
                    high -= self.HALF
                elif low >= self.FIRST_QTR and high < self.THIRD_QTR:
                    # E3情况
                    pending_bits += 1
                    low -= self.FIRST_QTR
                    high -= self.FIRST_QTR
                else:
                    break
                
                # 缩放
                low = 2 * low
                high = 2 * high + 1
        
        # 输出剩余的pending bits
        pending_bits += 1
        if low < self.FIRST_QTR:
            output_bits.append(0)
            while pending_bits > 0:
                output_bits.append(1)
                pending_bits -= 1
        else:
            output_bits.append(1)
            while pending_bits > 0:
                output_bits.append(0)
                pending_bits -= 1
        
        # 转换为字节
        return self._bits_to_bytes(output_bits)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码字节流
        
        Args:
            data: 编码的字节流
            probs_list: 每个位置的概率分布
            num_symbols: 要解码的符号数量
            
        Returns:
            解码出的符号序列
        """
        # 将字节转换为比特流
        input_bits = self._bytes_to_bits(data)
        
        # 初始化
        low = 0
        high = self.TOP_VALUE
        value = 0
        
        # 读取初始值
        for i in range(min(self.CODE_VALUE_BITS, len(input_bits))):
            value = (value << 1) | input_bits[i]
        bit_index = self.CODE_VALUE_BITS
        
        symbols = []
        
        # 逐个解码
        for probs in probs_list[:num_symbols]:
            # 获取累积概率
            cdf = self._compute_cdf(probs)
            
            # 找到对应的符号
            range_size = high - low + 1
            scaled_value = ((value - low + 1) * 65536 - 1) // range_size
            
            # 二分查找符号
            symbol = self._find_symbol(scaled_value, cdf)
            symbols.append(symbol)
            
            # 更新范围
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            high = low + (range_size * symbol_high // 65536) - 1
            low = low + (range_size * symbol_low // 65536)
            
            # 读取新比特
            while True:
                if high < self.HALF:
                    # 不做任何事
                    pass
                elif low >= self.HALF:
                    value -= self.HALF
                    low -= self.HALF
                    high -= self.HALF
                elif low >= self.FIRST_QTR and high < self.THIRD_QTR:
                    value -= self.FIRST_QTR
                    low -= self.FIRST_QTR
                    high -= self.FIRST_QTR
                else:
                    break
                
                # 缩放
                low = 2 * low
                high = 2 * high + 1
                value = 2 * value
                
                # 读取下一位
                if bit_index < len(input_bits):
                    value |= input_bits[bit_index]
                    bit_index += 1
        
        return symbols
    
    def _compute_cdf(self, probs: np.ndarray) -> np.ndarray:
        """
        计算累积概率分布，并量化到16位整数
        
        Args:
            probs: 概率分布
            
        Returns:
            量化后的累积概率 (0 到 65536)
        """
        # 归一化概率
        probs = probs / np.sum(probs)
        
        # 量化到16位
        cumul = np.zeros(len(probs) + 1, dtype=np.int64)
        cumul[0] = 0
        cumul[-1] = 65536
        
        # 计算累积概率并量化
        for i in range(1, len(probs)):
            cumul[i] = int(np.sum(probs[:i]) * 65536)
        
        # 确保严格递增
        for i in range(1, len(cumul)):
            if cumul[i] <= cumul[i-1]:
                cumul[i] = cumul[i-1] + 1
        
        cumul[-1] = 65536
        
        return cumul
    
    def _find_symbol(self, value: int, cdf: np.ndarray) -> int:
        """
        在CDF中查找对应的符号（二分查找）
        
        Args:
            value: 查找值
            cdf: 累积概率分布
            
        Returns:
            符号索引
        """
        # 二分查找
        left, right = 0, len(cdf) - 2
        
        while left < right:
            mid = (left + right + 1) // 2
            if cdf[mid] <= value:
                left = mid
            else:
                right = mid - 1
        
        return left
    
    def _bits_to_bytes(self, bits: List[int]) -> bytes:
        """将比特列表转换为字节"""
        # 填充到8的倍数
        while len(bits) % 8 != 0:
            bits.append(0)
        
        # 转换为字节
        result = bytearray()
        for i in range(0, len(bits), 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | bits[i + j]
            result.append(byte_val)
        
        return bytes(result)
    
    def _bytes_to_bits(self, data: bytes) -> List[int]:
        """将字节转换为比特列表"""
        bits = []
        for byte in data:
            for i in range(7, -1, -1):
                bits.append((byte >> i) & 1)
        return bits


# 兼容接口
class StableArithmeticEncoder:
    """稳定的算术编码器（使用Range Coder）"""
    
    def __init__(self):
        self.coder = RangeCoder()
    
    def encode(self, tokens: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码token序列"""
        return self.coder.encode(tokens, probs_list)
    
    def encode_with_metadata(self, tokens: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        """编码并返回元数据"""
        compressed = self.coder.encode(tokens, probs_list)
        
        metadata = {
            'num_tokens': len(tokens),
            'compressed_size': len(compressed),
            'tokens': tokens
        }
        
        return compressed, metadata


class StableArithmeticDecoder:
    """稳定的算术解码器（使用Range Coder）"""
    
    def __init__(self):
        self.coder = RangeCoder()
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        """解码字节流"""
        return self.coder.decode(data, probs_list, num_tokens)


if __name__ == "__main__":
    # 测试
    print("Testing Range Coder...")
    
    # 创建测试数据
    tokens = [100, 200, 50, 300, 150]
    probs_list = [
        np.random.dirichlet(np.ones(500)) for _ in range(5)
    ]
    
    # 确保实际token有合理的概率
    for i, token in enumerate(tokens):
        probs_list[i][token] = max(probs_list[i][token], 0.01)
        probs_list[i] = probs_list[i] / np.sum(probs_list[i])
    
    # 编码
    encoder = StableArithmeticEncoder()
    compressed = encoder.encode(tokens, probs_list)
    
    print(f"Original tokens: {tokens}")
    print(f"Compressed size: {len(compressed)} bytes")
    
    # 解码
    decoder = StableArithmeticDecoder()
    decoded = decoder.decode(compressed, probs_list, len(tokens))
    
    print(f"Decoded tokens: {decoded}")
    print(f"Verification: {tokens == decoded}")

