"""
基于概率的编码器
"""

import numpy as np
from typing import List, Tuple

class ProbabilityEncoder:
    """基于概率分布的编码器"""
    
    def __init__(self, method: str = "entropy"):
        """
        初始化编码器
        
        Args:
            method: 编码方法 ('entropy', 'huffman', 等)
        """
        self.method = method
    
    def calculate_entropy(self, probs: np.ndarray) -> float:
        """计算概率分布的熵"""
        # 避免log(0)
        probs = np.maximum(probs, 1e-10)
        entropy = -np.sum(probs * np.log2(probs))
        return entropy
    
    def calculate_theoretical_compression(
        self, 
        probs_list: List[np.ndarray], 
        targets: List[int]
    ) -> dict:
        """
        计算理论压缩率
        
        Args:
            probs_list: 概率分布列表
            targets: 目标token列表
            
        Returns:
            压缩统计信息
        """
        total_entropy = 0
        total_cross_entropy = 0
        
        for probs, target in zip(probs_list, targets):
            # 计算熵
            entropy = self.calculate_entropy(probs)
            total_entropy += entropy
            
            # 计算交叉熵
            target_prob = probs[target]
            cross_entropy = -np.log2(target_prob + 1e-10)
            total_cross_entropy += cross_entropy
        
        # 计算压缩率
        num_tokens = len(targets)
        avg_bits_per_token = total_cross_entropy / num_tokens if num_tokens > 0 else 0
        
        # 理论最优
        optimal_bits_per_token = total_entropy / num_tokens if num_tokens > 0 else 0
        
        return {
            'total_entropy': total_entropy,
            'total_cross_entropy': total_cross_entropy,
            'num_tokens': num_tokens,
            'avg_bits_per_token': avg_bits_per_token,
            'optimal_bits_per_token': optimal_bits_per_token,
            'compression_ratio': 8 / avg_bits_per_token if avg_bits_per_token > 0 else 0
        }
    
    def encode(self, probs_list: List[np.ndarray], targets: List[int]) -> bytes:
        """
        编码（简化版本）
        
        Args:
            probs_list: 概率分布列表
            targets: 目标token列表
            
        Returns:
            编码后的字节
        """
        import pickle
        import gzip
        
        data = {
            'probs': [p.tolist() for p in probs_list],
            'targets': targets
        }
        
        compressed = gzip.compress(pickle.dumps(data))
        return compressed

if __name__ == "__main__":
    # 测试
    encoder = ProbabilityEncoder()
    probs = np.random.dirichlet(np.ones(100), size=10)
    targets = [50] * 10
    
    stats = encoder.calculate_theoretical_compression(probs, targets)
    print(f"Average bits per token: {stats['avg_bits_per_token']:.2f}")
