"""
算术解码器：从压缩数据恢复原始token序列
"""

import numpy as np
import struct
from typing import List, Tuple
import math


class SimpleArithmeticDecoder:
    """简化版算术解码器（对应SimpleArithmeticEncoder）"""
    
    def __init__(self):
        """初始化解码器"""
        pass
    
    def compute_cumulative_probs(self, probs: np.ndarray) -> np.ndarray:
        """
        计算累积概率分布 (CDF)
        
        Args:
            probs: 概率分布数组
            
        Returns:
            cdf: 累积概率数组
        """
        probs = probs / np.sum(probs)
        cdf = np.zeros(len(probs) + 1)
        cdf[0] = 0.0
        cdf[1:] = np.cumsum(probs)
        cdf[-1] = 1.0
        return cdf
    
    def find_token(self, value: float, cdf: np.ndarray) -> int:
        """
        根据编码值和CDF找到对应的token
        
        Args:
            value: 归一化的编码值 [0, 1)
            cdf: 累积概率分布
            
        Returns:
            token_id: 对应的token ID
        """
        # 找到value落在哪个区间
        # cdf[i] <= value < cdf[i+1] 则返回 i
        for i in range(len(cdf) - 1):
            if cdf[i] <= value < cdf[i + 1]:
                return i
        
        # 边界情况：如果value = 1.0，返回最后一个token
        return len(cdf) - 2
    
    def decode(
        self,
        encoded_value: float,
        probs_list: List[np.ndarray],
        num_tokens: int
    ) -> List[int]:
        """
        解码token序列
        
        Args:
            encoded_value: 编码值（区间内的某个数）
            probs_list: 每步的概率分布（必须与编码时相同）
            num_tokens: 要解码的token数量
            
        Returns:
            tokens: 解码出的token ID列表
        """
        if len(probs_list) != num_tokens:
            raise ValueError(f"probs_list长度({len(probs_list)})必须等于num_tokens({num_tokens})")
        
        tokens = []
        low = 0.0
        high = 1.0
        
        print("\n" + "="*70)
        print("算术解码过程:")
        print("="*70)
        print(f"编码值: {encoded_value:.15f}")
        print(f"初始区间: [{low:.10f}, {high:.10f})")
        
        for step, probs in enumerate(probs_list, 1):
            # 计算累积概率
            cdf = self.compute_cumulative_probs(probs)
            
            # 将编码值归一化到当前区间 [0, 1)
            range_size = high - low
            normalized_value = (encoded_value - low) / range_size
            
            # 找到对应的token
            token_id = self.find_token(normalized_value, cdf)
            tokens.append(token_id)
            
            # 获取token的区间
            token_low = cdf[token_id]
            token_high = cdf[token_id + 1]
            token_prob = probs[token_id]
            
            # 更新区间（与编码过程相同）
            new_high = low + range_size * token_high
            new_low = low + range_size * token_low
            
            print(f"\n步骤 {step}:")
            print(f"  当前区间: [{low:.10f}, {high:.10f})")
            print(f"  归一化值: {normalized_value:.10f}")
            print(f"  解码Token ID: {token_id}")
            print(f"  Token概率: {token_prob:.6f} ({token_prob*100:.2f}%)")
            print(f"  Token区间: [{token_low:.6f}, {token_high:.6f})")
            print(f"  新区间: [{new_low:.10f}, {new_high:.10f})")
            
            low = new_low
            high = new_high
        
        print("\n" + "="*70)
        print(f"解码完成! 恢复了 {len(tokens)} 个tokens")
        print(f"Tokens: {tokens}")
        print("="*70)
        
        return tokens
    
    def decode_from_binary(
        self,
        binary_data: bytes,
        probs_list: List[np.ndarray],
        num_tokens: int
    ) -> List[int]:
        """
        从二进制数据解码
        
        Args:
            binary_data: 压缩的二进制数据
            probs_list: 每步的概率分布
            num_tokens: 要解码的token数量
            
        Returns:
            tokens: 解码出的token列表
        """
        # 从二进制恢复浮点数
        encoded_value = struct.unpack('d', binary_data)[0]
        
        # 解码
        tokens = self.decode(encoded_value, probs_list, num_tokens)
        
        return tokens


class IntegerArithmeticDecoder:
    """基于整数的算术解码器（对应IntegerArithmeticEncoder）"""
    
    def __init__(self, precision: int = 32):
        """
        初始化解码器
        
        Args:
            precision: 精度位数（必须与编码器相同）
        """
        self.precision = precision
        self.MAX_VALUE = (1 << precision) - 1
        self.HALF = 1 << (precision - 1)
        self.QUARTER = 1 << (precision - 2)
        self.THREE_QUARTERS = 3 * self.QUARTER
    
    def decode(
        self,
        compressed_data: bytes,
        probs_list: List[np.ndarray],
        num_tokens: int
    ) -> List[int]:
        """
        解码token序列
        
        Args:
            compressed_data: 压缩的字节数据
            probs_list: 每步的概率分布
            num_tokens: 要解码的token数量
            
        Returns:
            tokens: 解码出的token列表
        """
        # 将字节转换为比特流
        input_bits = []
        for byte in compressed_data:
            for i in range(7, -1, -1):
                input_bits.append((byte >> i) & 1)
        
        tokens = []
        low = 0
        high = self.MAX_VALUE
        value = 0
        
        # 读取初始值
        for i in range(self.precision):
            if i < len(input_bits):
                value = (value << 1) | input_bits[i]
            else:
                value = value << 1
        
        bit_index = self.precision
        
        print("\n" + "="*70)
        print("整数算术解码过程:")
        print("="*70)
        
        for step, probs in enumerate(probs_list[:num_tokens], 1):
            # 计算CDF
            probs_normalized = probs / np.sum(probs)
            cdf = np.zeros(len(probs) + 1, dtype=np.int64)
            cdf[1:] = np.cumsum(probs_normalized * self.MAX_VALUE).astype(np.int64)
            cdf[-1] = self.MAX_VALUE
            
            # 找到对应的token
            range_size = high - low + 1
            scaled_value = ((value - low + 1) * self.MAX_VALUE - 1) // range_size
            
            # 二分查找token
            token_id = 0
            for i in range(len(cdf) - 1):
                if cdf[i] <= scaled_value < cdf[i + 1]:
                    token_id = i
                    break
            
            tokens.append(token_id)
            
            # 更新区间
            token_low = cdf[token_id]
            token_high = cdf[token_id + 1]
            high = low + (range_size * token_high) // self.MAX_VALUE - 1
            low = low + (range_size * token_low) // self.MAX_VALUE
            
            # 区间重归一化
            while True:
                if high < self.HALF:
                    # 不做任何事
                    pass
                elif low >= self.HALF:
                    low -= self.HALF
                    high -= self.HALF
                    value -= self.HALF
                elif low >= self.QUARTER and high < self.THREE_QUARTERS:
                    low -= self.QUARTER
                    high -= self.QUARTER
                    value -= self.QUARTER
                else:
                    break
                
                # 缩放并读取下一位
                low = 2 * low
                high = 2 * high + 1
                value = 2 * value
                
                if bit_index < len(input_bits):
                    value |= input_bits[bit_index]
                    bit_index += 1
            
            if step <= 3:
                print(f"步骤 {step}: 解码 Token {token_id}")
        
        print(f"\n解码完成! 恢复了 {len(tokens)} 个tokens")
        print("="*70)
        
        return tokens


if __name__ == "__main__":
    # 简单测试
    print("测试算术解码器...")
    
    # 使用与编码器测试相同的数据
    tokens_original = [1, 2, 0]
    probs_list = [
        np.array([0.1, 0.6, 0.3]),
        np.array([0.2, 0.1, 0.7]),
        np.array([0.5, 0.3, 0.2])
    ]
    
    # 假设编码值为 0.5（实际应该从编码器获得）
    encoded_value = 0.5
    
    decoder = SimpleArithmeticDecoder()
    tokens_decoded = decoder.decode(encoded_value, probs_list, len(tokens_original))
    
    print(f"\n原始tokens: {tokens_original}")
    print(f"解码tokens: {tokens_decoded}")
    print(f"是否匹配: {tokens_original == tokens_decoded}")


