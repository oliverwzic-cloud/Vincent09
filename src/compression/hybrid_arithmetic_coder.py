"""
混合优化的算术编码器
结合 ultra_precise_ac.py 的高精度编码和智能概率处理
方案2：混合优化 - 结合两个版本的优点
"""

import numpy as np
import struct
from typing import List, Tuple, Dict
import math
from decimal import Decimal, getcontext

# 设置高精度
getcontext().prec = 60


class HybridArithmeticEncoder:
    """
    混合优化的算术编码器
    结合优势：
    1. ultra_precise_ac 的高精度编码
    2. 智能概率归一化和处理
    3. 批量编码支持
    4. 自适应精度调整
    """
    
    def __init__(self, block_size: int = 15, min_prob: float = 1e-10):
        """
        初始化编码器
        
        Args:
            block_size: 分块大小
            min_prob: 最小概率阈值
        """
        self.block_size = block_size
        self.min_prob = min_prob
        self.encoder = UltraPreciseBlockEncoder(block_size=block_size)
    
    def normalize_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """
        智能概率归一化
        
        Args:
            probs: 原始概率分布
            
        Returns:
            归一化后的概率分布
        """
        # 应用最小概率阈值，防止零概率
        probs = np.maximum(probs, self.min_prob)
        
        # 归一化
        probs = probs / np.sum(probs)
        
        return probs
    
    def build_cdf(self, probs: np.ndarray) -> List[Decimal]:
        """
        构建高精度CDF
        
        Args:
            probs: 概率分布
            
        Returns:
            累积分布函数
        """
        # 归一化概率
        probs = self.normalize_probabilities(probs)
        
        # 使用numpy cumsum，然后转Decimal（保证一致性）
        cdf_np = np.concatenate([[0], np.cumsum(probs)])
        cdf_np[-1] = 1.0  # 强制最后一个为1
        
        # 转为Decimal列表
        cdf = [Decimal(str(float(x))) for x in cdf_np]
        return cdf
    
    def encode_single(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码单个序列（使用ultra_precise_ac的核心算法）
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码后的字节数据
        """
        if len(symbols) == 0:
            return b''
        
        # 初始化为Decimal
        low = Decimal('0')
        high = Decimal('1')
        
        for symbol, probs in zip(symbols, probs_list):
            # 构建CDF
            cdf = self.build_cdf(probs)
            
            # 确保symbol在有效范围内
            if symbol >= len(cdf) - 1:
                symbol = len(cdf) - 2
            
            # 获取符号区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            # 更新区间（全Decimal运算）
            range_size = high - low
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        # 选择编码值：使用偏向high的值以避免精度损失
        value = low + (high - low) * Decimal('0.75')
        
        # 转换为double（8字节）
        return struct.pack('d', float(value))
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码符号序列（支持分块）
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码后的字节数据
        """
        if len(symbols) <= self.block_size:
            # 短序列直接编码
            return self.encode_single(symbols, probs_list)
        else:
            # 长序列分块编码
            return self.encode_blocks(symbols, probs_list)
    
    def encode_blocks(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        分块编码
        
        Args:
            symbols: 符号序列
            probs_list: 概率分布列表
            
        Returns:
            编码后的字节数据
        """
        all_blocks = []
        block_sizes = []
        
        num_blocks = (len(symbols) + self.block_size - 1) // self.block_size
        
        for i in range(num_blocks):
            start = i * self.block_size
            end = min(start + self.block_size, len(symbols))
            
            block_symbols = symbols[start:end]
            block_probs = probs_list[start:end]
            
            # 编码块
            block_data = self.encode_single(block_symbols, block_probs)
            all_blocks.append(block_data)
            block_sizes.append(len(block_symbols))
        
        # 紧凑头部
        header = struct.pack('H', num_blocks)
        for size in block_sizes:
            header += struct.pack('B', size)
        
        data = header + b''.join(all_blocks)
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
        
        # 估算实际压缩大小
        if len(symbols) <= self.block_size:
            actual_size = 8  # 单块编码
        else:
            num_blocks = (len(symbols) + self.block_size - 1) // self.block_size
            actual_size = 2 + num_blocks + (num_blocks * 8)  # 头部 + 数据
        
        return {
            'total_bits': total_bits,
            'total_entropy': total_entropy,
            'theoretical_bytes': total_bits / 8,
            'estimated_actual_bytes': actual_size,
            'compression_efficiency': (total_bits / 8) / actual_size if actual_size > 0 else 0
        }


class HybridArithmeticDecoder:
    """
    混合优化的算术解码器
    """
    
    def __init__(self, block_size: int = 15, min_prob: float = 1e-10):
        self.block_size = block_size
        self.min_prob = min_prob
    
    def normalize_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """归一化概率分布"""
        probs = np.maximum(probs, self.min_prob)
        probs = probs / np.sum(probs)
        return probs
    
    def build_cdf(self, probs: np.ndarray) -> List[Decimal]:
        """构建高精度CDF"""
        probs = self.normalize_probabilities(probs)
        cdf_np = np.concatenate([[0], np.cumsum(probs)])
        cdf_np[-1] = 1.0
        cdf = [Decimal(str(float(x))) for x in cdf_np]
        return cdf
    
    def decode_single(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码单个序列
        """
        if len(data) < 8:
            return []
        
        # 恢复值为Decimal
        value_float = struct.unpack('d', data)[0]
        value = Decimal(repr(value_float))
        
        symbols = []
        low = Decimal('0')
        high = Decimal('1')
        
        for probs in probs_list[:num_symbols]:
            cdf = self.build_cdf(probs)
            
            # 归一化值
            range_size = high - low
            
            if range_size < Decimal('1e-20'):
                # 极端情况：使用最大概率
                symbol = int(np.argmax(probs))
            else:
                scaled_value = (value - low) / range_size
                
                # 查找符号
                symbol = 0
                for i in range(len(cdf) - 1):
                    if i == len(cdf) - 2:  # 最后一个符号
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
            
            # 更新区间
            symbol_low = cdf[symbol]
            symbol_high = cdf[symbol + 1]
            
            high = low + range_size * symbol_high
            low = low + range_size * symbol_low
        
        return symbols
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码符号序列

        与 HybridArithmeticEncoder.encode 对齐：
        - len(symbols) <= block_size：encode_single → 固定 8 bytes
        - len(symbols) > block_size：encode_blocks → uint16(num_blocks) + num_blocks 个 uint8(块内符号数)
          + num_blocks 个各 8 bytes 的块载荷；总长 = 2 + num_blocks + 8 * num_blocks
        旧逻辑用 len(data) % 8 == 0 判断分块会把 20 bytes（两块）误判为单块，导致 struct.unpack('d') 失败。
        """
        if len(data) < 8:
            return []

        # 单块：恰好 8 字节 double
        if len(data) == 8:
            return self.decode_single(data, probs_list, num_symbols)

        # 分块：按 encode_blocks 头部与载荷总长识别
        num_blocks_hdr = struct.unpack('H', data[0:2])[0]
        if num_blocks_hdr < 1:
            return []

        expected_len = 2 + num_blocks_hdr + 8 * num_blocks_hdr
        if len(data) != expected_len:
            return []

        n_probs = len(probs_list)
        if n_probs == 0:
            return []

        expected_blocks = (n_probs + self.block_size - 1) // self.block_size
        if num_blocks_hdr != expected_blocks:
            return []

        return self.decode_blocks(data, probs_list)
    
    def decode_blocks(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        分块解码
        """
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
            block_symbols = self.decode_single(block_data, block_probs, block_size)
            all_symbols.extend(block_symbols)
            
            probs_offset += block_size
        
        return all_symbols


# 导入ultra_precise_ac的类（支持直接运行与包内导入）
try:
    from .ultra_precise_ac import UltraPreciseBlockEncoder
except ImportError:
    import sys
    from pathlib import Path
    _dir = Path(__file__).resolve().parent
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
    from ultra_precise_ac import UltraPreciseBlockEncoder


# 便捷函数
def compress_with_hybrid_arithmetic_coding(symbols: List[int], probs_list: List[np.ndarray], 
                                         block_size: int = 15) -> Tuple[bytes, Dict]:
    """
    使用混合算术编码压缩符号序列
    
    Args:
        symbols: 符号序列
        probs_list: 概率分布列表
        block_size: 分块大小
        
    Returns:
        (压缩数据, 压缩信息)
    """
    encoder = HybridArithmeticEncoder(block_size=block_size)
    
    # 获取压缩信息
    info = encoder.get_compression_info(symbols, probs_list)
    
    # 实际编码
    compressed_data = encoder.encode(symbols, probs_list)
    
    # 更新实际大小
    info['actual_bytes'] = len(compressed_data)
    info['actual_compression_ratio'] = len(compressed_data) / (len(symbols) * 4) if len(symbols) > 0 else 0
    
    return compressed_data, info


def decompress_with_hybrid_arithmetic_coding(data: bytes, probs_list: List[np.ndarray], 
                                           num_symbols: int, block_size: int = 15) -> List[int]:
    """
    使用混合算术编码解压缩符号序列
    
    Args:
        data: 压缩数据
        probs_list: 概率分布列表
        num_symbols: 符号数量
        block_size: 分块大小
        
    Returns:
        解压缩的符号序列
    """
    decoder = HybridArithmeticDecoder(block_size=block_size)
    return decoder.decode(data, probs_list, num_symbols)




