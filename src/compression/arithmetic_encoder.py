"""
算术编码器：基于概率分布的算术编码实现
"""

import numpy as np
import math
from typing import List, Tuple
import struct


class SimpleArithmeticEncoder:
    """简化版算术编码器（使用浮点数，适合短文本）"""
    
    def __init__(self, precision: int = 64):
        """
        初始化编码器
        
        Args:
            precision: 精度位数（32或64）
        """
        self.precision = precision
        
    def compute_cumulative_probs(self, probs: np.ndarray) -> np.ndarray:
        """
        计算累积概率分布 (CDF)
        
        Args:
            probs: 概率分布数组 [p1, p2, ..., pn]
            
        Returns:
            cdf: 累积概率 [0, p1, p1+p2, ..., 1.0]
        """
        # 确保概率和为1
        probs = probs / np.sum(probs)
        
        # 计算累积分布
        cdf = np.zeros(len(probs) + 1)
        cdf[0] = 0.0
        cdf[1:] = np.cumsum(probs)
        cdf[-1] = 1.0  # 确保最后一个是1.0
        
        return cdf
    
    def encode(
        self, 
        tokens: List[int], 
        probs_list: List[np.ndarray]
    ) -> Tuple[float, float, int]:
        """
        编码token序列
        
        Args:
            tokens: 目标token ID列表
            probs_list: 每步的概率分布列表
            
        Returns:
            (low, high, num_bits): 最终区间和需要的比特数
        """
        if len(tokens) != len(probs_list):
            raise ValueError("tokens和probs_list长度必须相同")
        
        # 初始化区间 [0, 1)
        low = 0.0
        high = 1.0
        
        print("\n" + "="*70)
        print("算术编码过程:")
        print("="*70)
        print(f"初始区间: [{low:.10f}, {high:.10f})")
        
        # 逐个编码token
        for step, (token_id, probs) in enumerate(zip(tokens, probs_list), 1):
            # 计算累积概率
            cdf = self.compute_cumulative_probs(probs)
            
            # 获取当前token的区间
            token_low = cdf[token_id]
            token_high = cdf[token_id + 1]
            token_prob = probs[token_id]
            
            # 计算新的区间
            range_size = high - low
            new_high = low + range_size * token_high
            new_low = low + range_size * token_low
            
            print(f"\n步骤 {step}:")
            print(f"  Token ID: {token_id}")
            print(f"  Token概率: {token_prob:.6f} ({token_prob*100:.2f}%)")
            print(f"  Token在CDF中的区间: [{token_low:.6f}, {token_high:.6f})")
            print(f"  当前总区间: [{low:.10f}, {high:.10f})")
            print(f"  区间大小: {range_size:.10e}")
            print(f"  新区间: [{new_low:.10f}, {new_high:.10f})")
            print(f"  新区间大小: {new_high - new_low:.10e}")
            
            # 更新区间
            low = new_low
            high = new_high
            
            # 检查精度
            if high - low < 1e-15:
                print(f"  ⚠️ 警告: 区间太小，可能损失精度")
        
        # 计算需要的比特数（理论值）
        num_bits = math.ceil(-math.log2(high - low))
        
        print("\n" + "="*70)
        print(f"最终区间: [{low:.15f}, {high:.15f})")
        print(f"区间大小: {high - low:.15e}")
        print(f"理论比特数: {num_bits}")
        print("="*70)
        
        return low, high, num_bits
    
    def encode_to_binary(
        self, 
        tokens: List[int], 
        probs_list: List[np.ndarray]
    ) -> Tuple[bytes, dict]:
        """
        编码并转换为二进制数据
        
        Args:
            tokens: 目标token ID列表
            probs_list: 每步的概率分布列表
            
        Returns:
            (compressed_data, metadata): 压缩数据和元数据
        """
        # 算术编码
        low, high, num_bits = self.encode(tokens, probs_list)
        
        # 选择区间中点作为编码值
        encoded_value = (low + high) / 2.0
        
        # 转换为二进制（使用double精度）
        binary_data = struct.pack('d', encoded_value)
        
        # 元数据
        metadata = {
            'num_tokens': len(tokens),
            'encoded_value': encoded_value,
            'low': low,
            'high': high,
            'num_bits_theoretical': num_bits,
            'num_bits_actual': len(binary_data) * 8,
            'tokens': tokens
        }
        
        return binary_data, metadata
    
    def calculate_compression_stats(
        self,
        original_text: str,
        tokens: List[int],
        probs_list: List[np.ndarray],
        metadata: dict
    ) -> dict:
        """
        计算压缩统计信息
        
        Returns:
            统计字典
        """
        # 原始大小
        original_bytes = len(original_text.encode('utf-8'))
        original_bits = original_bytes * 8
        
        # 压缩后大小
        compressed_bits_theoretical = metadata['num_bits_theoretical']
        compressed_bits_actual = metadata['num_bits_actual']
        
        # 理论最优（基于熵）
        total_entropy = 0.0
        total_cross_entropy = 0.0
        
        for token_id, probs in zip(tokens, probs_list):
            token_prob = probs[token_id]
            cross_entropy = -math.log2(token_prob + 1e-10)
            total_cross_entropy += cross_entropy
            
            # 熵
            probs_safe = np.maximum(probs, 1e-10)
            entropy = -np.sum(probs_safe * np.log2(probs_safe))
            total_entropy += entropy
        
        stats = {
            'original_text': original_text,
            'original_bytes': original_bytes,
            'original_bits': original_bits,
            'num_tokens': len(tokens),
            
            'compressed_bits_theoretical': compressed_bits_theoretical,
            'compressed_bits_actual': compressed_bits_actual,
            'compressed_bytes_actual': compressed_bits_actual // 8,
            
            'compression_ratio_theoretical': original_bits / compressed_bits_theoretical,
            'compression_ratio_actual': original_bits / compressed_bits_actual,
            
            'bits_per_token_theoretical': compressed_bits_theoretical / len(tokens),
            'bits_per_token_actual': compressed_bits_actual / len(tokens),
            
            'cross_entropy_bits': total_cross_entropy,
            'entropy_bits': total_entropy,
            
            'efficiency': total_cross_entropy / compressed_bits_theoretical,
            
            'savings_vs_utf8': original_bits - compressed_bits_actual,
            'savings_percentage': (1 - compressed_bits_actual / original_bits) * 100
        }
        
        return stats


class IntegerArithmeticEncoder:
    """基于整数的算术编码器（生产级，适合长文本）"""
    
    def __init__(self, precision: int = 32):
        """
        初始化编码器
        
        Args:
            precision: 精度位数（建议32或64）
        """
        self.precision = precision
        self.MAX_VALUE = (1 << precision) - 1
        self.HALF = 1 << (precision - 1)
        self.QUARTER = 1 << (precision - 2)
        self.THREE_QUARTERS = 3 * self.QUARTER
        
    def encode(
        self, 
        tokens: List[int], 
        probs_list: List[np.ndarray]
    ) -> bytes:
        """
        使用整数算术编码
        
        Args:
            tokens: 目标token ID列表
            probs_list: 每步的概率分布列表
            
        Returns:
            压缩后的字节数据
        """
        # 初始化
        low = 0
        high = self.MAX_VALUE
        pending_bits = 0
        output_bits = []
        
        print("\n" + "="*70)
        print("整数算术编码过程 (生产级):")
        print("="*70)
        
        for step, (token_id, probs) in enumerate(zip(tokens, probs_list), 1):
            # 计算CDF（整数版本）
            probs_normalized = probs / np.sum(probs)
            cdf = np.zeros(len(probs) + 1, dtype=np.int64)
            cdf[1:] = np.cumsum(probs_normalized * self.MAX_VALUE).astype(np.int64)
            cdf[-1] = self.MAX_VALUE
            
            # 获取token区间
            token_low = cdf[token_id]
            token_high = cdf[token_id + 1]
            
            # 更新区间
            range_size = high - low + 1
            high = low + (range_size * token_high) // self.MAX_VALUE - 1
            low = low + (range_size * token_low) // self.MAX_VALUE
            
            # 区间重归一化（避免下溢）
            while True:
                if high < self.HALF:
                    # 输出0
                    output_bits.append(0)
                    for _ in range(pending_bits):
                        output_bits.append(1)
                    pending_bits = 0
                    
                elif low >= self.HALF:
                    # 输出1
                    output_bits.append(1)
                    for _ in range(pending_bits):
                        output_bits.append(0)
                    pending_bits = 0
                    low -= self.HALF
                    high -= self.HALF
                    
                elif low >= self.QUARTER and high < self.THREE_QUARTERS:
                    # E3情况
                    pending_bits += 1
                    low -= self.QUARTER
                    high -= self.QUARTER
                    
                else:
                    break
                
                # 缩放
                low = 2 * low
                high = 2 * high + 1
            
            if step <= 3:  # 只打印前3步
                print(f"步骤 {step}: Token {token_id}, 输出 {len(output_bits)} bits")
        
        # 输出最后的pending bits
        pending_bits += 1
        if low < self.QUARTER:
            output_bits.append(0)
            for _ in range(pending_bits):
                output_bits.append(1)
        else:
            output_bits.append(1)
            for _ in range(pending_bits):
                output_bits.append(0)
        
        print(f"\n总输出比特数: {len(output_bits)}")
        print("="*70)
        
        # 转换为字节
        output_bytes = bytearray()
        for i in range(0, len(output_bits), 8):
            byte_bits = output_bits[i:i+8]
            # 补齐到8位
            while len(byte_bits) < 8:
                byte_bits.append(0)
            byte_value = sum(bit << (7-j) for j, bit in enumerate(byte_bits))
            output_bytes.append(byte_value)
        
        return bytes(output_bytes)


if __name__ == "__main__":
    # 简单测试
    print("测试算术编码器...")
    
    # 创建简单的测试数据
    tokens = [1, 2, 0]
    probs_list = [
        np.array([0.1, 0.6, 0.3]),  # token 1 的概率是 0.6
        np.array([0.2, 0.1, 0.7]),  # token 2 的概率是 0.7
        np.array([0.5, 0.3, 0.2])   # token 0 的概率是 0.5
    ]
    
    encoder = SimpleArithmeticEncoder()
    low, high, num_bits = encoder.encode(tokens, probs_list)
    
    print(f"\n测试完成!")
    print(f"编码值可以是区间 [{low}, {high}) 内的任意值")


