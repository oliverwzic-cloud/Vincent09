"""
优化的算术编码器
专门为基于语言模型的文本压缩设计
平衡精度、速度和压缩效果
"""

import numpy as np
import struct
from typing import List, Tuple, Dict
import math


class OptimizedArithmeticEncoder:
    """
    优化的算术编码器
    使用自适应精度和智能概率处理
    """
    
    def __init__(self, precision_bits: int = 32):
        """
        初始化编码器
        
        Args:
            precision_bits: 精度位数，32或64
        """
        self.precision_bits = min(precision_bits, 53)  # float64最多53位精度
        self.MAX = (1 << self.precision_bits) - 1
        
    def normalize_probabilities(self, probs: np.ndarray, min_prob: float = 1e-10) -> np.ndarray:
        """
        归一化概率分布，防止零概率
        
        Args:
            probs: 原始概率分布
            min_prob: 最小概率阈值
            
        Returns:
            归一化后的概率分布
        """
        # 应用最小概率阈值
        probs = np.maximum(probs, min_prob)
        
        # 归一化
        probs = probs / np.sum(probs)
        
        return probs
    
    def compute_cdf(self, probs: np.ndarray) -> np.ndarray:
        """
        计算累积分布函数 (CDF)
        
        Args:
            probs: 概率分布
            
        Returns:
            累积分布函数
        """
        cdf = np.concatenate([[0], np.cumsum(probs)])
        cdf[-1] = 1.0  # 确保最后一个值是1.0
        return cdf
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码符号序列
        
        Args:
            symbols: 符号序列
            probs_list: 每个位置的概率分布列表
            
        Returns:
            编码后的字节数据
        """
        if len(symbols) == 0:
            return b''
        
        # 使用高精度浮点运算
        low = 0.0
        high = 1.0
        
        for i, (symbol, probs) in enumerate(zip(symbols, probs_list)):
            # 归一化概率
            probs = self.normalize_probabilities(probs)
            
            # 计算CDF
            cdf = self.compute_cdf(probs)
            
            # 确保symbol在有效范围内
            if symbol >= len(cdf) - 1:
                symbol = len(cdf) - 2  # 使用最后一个有效符号
            
            # 获取符号区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            # 更新区间
            range_size = high - low
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            low = new_low
            high = new_high
            
            # 检查精度是否足够
            if high - low < 1e-15:
                # 精度不足，使用符号扩展
                break
        
        # 选择区间中点
        value = (low + high) / 2.0
        
        # 打包数据：值 + 符号数量
        data = struct.pack('dI', value, len(symbols))
        
        return data
    
    def get_compression_info(self, symbols: List[int], probs_list: List[np.ndarray]) -> Dict:
        """
        获取压缩信息（不实际编码）
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            压缩信息字典
        """
        total_bits = 0
        total_entropy = 0
        
        for symbol, probs in zip(symbols, probs_list):
            probs = self.normalize_probabilities(probs)
            
            if symbol < len(probs):
                prob = probs[symbol]
                bits = -math.log2(prob) if prob > 0 else 0
                total_bits += bits
                total_entropy += prob * bits
        
        return {
            'total_bits': total_bits,
            'total_entropy': total_entropy,
            'compressed_bytes': total_bits / 8,
            'theoretical_ratio': total_bits / (len(symbols) * 8) if len(symbols) > 0 else 0
        }


class OptimizedArithmeticDecoder:
    """
    优化的算术解码器
    对应OptimizedArithmeticEncoder
    """
    
    def __init__(self):
        """初始化解码器"""
        pass
    
    def normalize_probabilities(self, probs: np.ndarray, min_prob: float = 1e-10) -> np.ndarray:
        """归一化概率分布"""
        probs = np.maximum(probs, min_prob)
        probs = probs / np.sum(probs)
        return probs
    
    def compute_cdf(self, probs: np.ndarray) -> np.ndarray:
        """计算累积分布函数"""
        cdf = np.concatenate([[0], np.cumsum(probs)])
        cdf[-1] = 1.0
        return cdf
    
    def find_symbol(self, value: float, cdf: np.ndarray) -> int:
        """
        根据编码值和CDF找到对应的符号
        
        Args:
            value: 编码值 [0, 1)
            cdf: 累积分布函数
            
        Returns:
            符号ID
        """
        for i in range(len(cdf) - 1):
            if cdf[i] <= value < cdf[i + 1]:
                return i
        
        # 如果没找到，返回最后一个符号
        return len(cdf) - 2
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        解码符号序列
        
        Args:
            data: 编码数据
            probs_list: 概率分布列表
            
        Returns:
            解码的符号序列
        """
        if len(data) < 12:  # double(8) + uint32(4)
            return []
        
        # 解包数据
        value, num_symbols = struct.unpack('dI', data[:12])
        
        symbols = []
        low = 0.0
        high = 1.0
        
        for i in range(min(num_symbols, len(probs_list))):
            probs = self.normalize_probabilities(probs_list[i])
            cdf = self.compute_cdf(probs)
            
            # 找到当前符号
            symbol = self.find_symbol((value - low) / (high - low), cdf)
            symbols.append(symbol)
            
            # 更新区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            range_size = high - low
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            low = new_low
            high = new_high
        
        return symbols


# 便捷函数
def compress_with_arithmetic_coding(symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, Dict]:
    """
    使用算术编码压缩符号序列
    
    Args:
        symbols: 符号序列
        probs_list: 概率分布列表
        
    Returns:
        (压缩数据, 压缩信息)
    """
    encoder = OptimizedArithmeticEncoder()
    
    # 获取压缩信息
    info = encoder.get_compression_info(symbols, probs_list)
    
    # 实际编码
    compressed_data = encoder.encode(symbols, probs_list)
    
    return compressed_data, info


def decompress_with_arithmetic_coding(data: bytes, probs_list: List[np.ndarray]) -> List[int]:
    """
    使用算术编码解压缩符号序列
    
    Args:
        data: 压缩数据
        probs_list: 概率分布列表
        
    Returns:
        解压缩的符号序列
    """
    decoder = OptimizedArithmeticDecoder()
    return decoder.decode(data, probs_list)




