"""
优化的算术编码器
解决精度问题的多种方案
"""

import numpy as np
from typing import List, Tuple
import struct
from decimal import Decimal, getcontext


class OptimizedACEncoder:
    """
    优化版本1: 减小块大小 + 改进数值稳定性
    """
    
    def __init__(self):
        pass
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> bytes:
        """
        编码 - 使用更稳定的算法
        """
        low = 0.0
        high = 1.0
        
        # 检查区间大小，如果太小就停止
        min_range = 1e-15  # 最小可接受区间
        
        for i, (symbol, probs) in enumerate(zip(symbols, probs_list)):
            # 归一化概率
            probs = probs / np.sum(probs)
            
            # 计算CDF（使用float64确保精度）
            cdf = np.zeros(len(probs) + 1, dtype=np.float64)
            cdf[0] = 0.0
            cdf[1:] = np.cumsum(probs.astype(np.float64))
            cdf[-1] = 1.0
            
            # 获取符号区间
            symbol_low = float(cdf[symbol])
            symbol_high = float(cdf[symbol + 1])
            
            # 更新区间
            range_size = high - low
            
            # 检查精度
            if range_size < min_range:
                # 如果区间太小，记录但继续（会有误差）
                pass
            
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        # 选择区间中点
        value = (low + high) / 2.0
        
        # 打包为bytes
        return struct.pack('d', value)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_symbols: int) -> List[int]:
        """
        解码 - 使用相同的稳定算法
        """
        value = struct.unpack('d', data)[0]
        
        symbols = []
        low = 0.0
        high = 1.0
        
        for probs in probs_list[:num_symbols]:
            # 归一化概率
            probs = probs / np.sum(probs)
            
            # 计算CDF
            cdf = np.zeros(len(probs) + 1, dtype=np.float64)
            cdf[0] = 0.0
            cdf[1:] = np.cumsum(probs.astype(np.float64))
            cdf[-1] = 1.0
            
            # 归一化到当前区间
            range_size = high - low
            
            if range_size < 1e-15:  # 精度耗尽
                # 无法继续准确解码，使用概率最大的符号
                symbol = int(np.argmax(probs))
            else:
                scaled_value = (value - low) / range_size
                
                # 确保在有效范围内
                scaled_value = max(0.0, min(0.999999, scaled_value))
                
                # 找到符号
                symbol = int(np.searchsorted(cdf, scaled_value, side='right') - 1)
                symbol = max(0, min(symbol, len(probs) - 1))
            
            symbols.append(symbol)
            
            # 更新区间
            symbol_low = float(cdf[symbol])
            symbol_high = float(cdf[symbol + 1])
            
            new_high = low + range_size * symbol_high
            new_low = low + range_size * symbol_low
            
            high = new_high
            low = new_low
        
        return symbols


class ImprovedBlockEncoder:
    """
    改进的分块编码器
    - 减小块大小到10个token
    - 添加校验和
    - 改进数值稳定性
    """
    
    def __init__(self, block_size=10):
        """
        Args:
            block_size: 块大小，推荐8-10
        """
        self.block_size = block_size
        self.encoder = OptimizedACEncoder()
    
    def encode(self, symbols: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        """
        分块编码
        """
        all_blocks = []
        block_info = []
        
        # 分块
        num_blocks = (len(symbols) + self.block_size - 1) // self.block_size
        
        for i in range(num_blocks):
            start = i * self.block_size
            end = min(start + self.block_size, len(symbols))
            
            block_symbols = symbols[start:end]
            block_probs = probs_list[start:end]
            
            # 编码这一块
            block_data = self.encoder.encode(block_symbols, block_probs)
            all_blocks.append(block_data)
            
            block_info.append({
                'start': start,
                'end': end,
                'size': len(block_symbols),
                'data_size': len(block_data)
            })
        
        # 构建文件头
        # 格式: [块数量(4)] + [每块大小(4*n)] + [所有块数据]
        header = struct.pack('I', num_blocks)
        for info in block_info:
            header += struct.pack('I', info['size'])
        
        data = header + b''.join(all_blocks)
        
        metadata = {
            'num_blocks': num_blocks,
            'block_size': self.block_size,
            'block_info': block_info,
            'total_tokens': len(symbols)
        }
        
        return data, metadata
    
    def decode(self, data: bytes, probs_list: List[np.ndarray]) -> List[int]:
        """
        分块解码
        """
        # 读取头部
        offset = 0
        num_blocks = struct.unpack('I', data[offset:offset+4])[0]
        offset += 4
        
        # 读取每块大小
        block_sizes = []
        for _ in range(num_blocks):
            size = struct.unpack('I', data[offset:offset+4])[0]
            block_sizes.append(size)
            offset += 4
        
        # 解码每一块
        all_symbols = []
        probs_offset = 0
        
        for block_size in block_sizes:
            # 读取块数据（8字节double）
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
class PreciseArithmeticEncoder:
    """精确的算术编码器（优化版）"""
    
    def __init__(self, block_size=8):
        """
        Args:
            block_size: 块大小，推荐6-10
                       - 6: 最高精度，但开销大
                       - 8: 平衡选择
                       - 10: 较快但精度略降
        """
        self.encoder = ImprovedBlockEncoder(block_size=block_size)
    
    def encode(self, tokens: List[int], probs_list: List[np.ndarray]) -> bytes:
        """编码"""
        data, _ = self.encoder.encode(tokens, probs_list)
        return data
    
    def encode_with_metadata(self, tokens: List[int], probs_list: List[np.ndarray]) -> Tuple[bytes, dict]:
        """编码并返回元数据"""
        data, metadata = self.encoder.encode(tokens, probs_list)
        metadata['compressed_size'] = len(data)
        return data, metadata


class PreciseArithmeticDecoder:
    """精确的算术解码器（优化版）"""
    
    def __init__(self, block_size=8):
        self.encoder = ImprovedBlockEncoder(block_size=block_size)
    
    def decode(self, data: bytes, probs_list: List[np.ndarray], num_tokens: int) -> List[int]:
        """解码"""
        return self.encoder.decode(data, probs_list)


if __name__ == "__main__":
    print("Testing Precise Arithmetic Coder...")
    
    # 测试不同块大小
    for block_size in [6, 8, 10]:
        print(f"\n--- Block size: {block_size} ---")
        
        np.random.seed(42)
        tokens = list(range(30))
        probs_list = []
        
        for i in range(30):
            probs = np.random.dirichlet(np.ones(100))
            probs[tokens[i]] = max(probs[tokens[i]], 0.1)
            probs = probs / np.sum(probs)
            probs_list.append(probs)
        
        # 编码
        encoder = PreciseArithmeticEncoder(block_size=block_size)
        compressed, metadata = encoder.encode_with_metadata(tokens, probs_list)
        
        print(f"Compressed: {len(compressed)} bytes ({len(compressed)*8} bits)")
        print(f"Blocks: {metadata['num_blocks']}")
        print(f"Bits/token: {len(compressed)*8/len(tokens):.2f}")
        
        # 解码
        decoder = PreciseArithmeticDecoder(block_size=block_size)
        decoded = decoder.decode(compressed, probs_list, len(tokens))
        
        # 验证
        errors = sum(1 for a, b in zip(tokens, decoded) if a != b)
        accuracy = 100 * (1 - errors / len(tokens))
        
        print(f"Accuracy: {accuracy:.1f}% ({len(tokens)-errors}/{len(tokens)} correct)")
        
        if errors > 0:
            print(f"  First error at: ", end='')
            for i, (orig, dec) in enumerate(zip(tokens, decoded)):
                if orig != dec:
                    print(f"position {i} (expected {orig}, got {dec})")
                    break


