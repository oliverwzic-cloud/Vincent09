"""
概率提取器：从预训练模型提取token概率分布
"""

import torch
import numpy as np
from typing import List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

class ProbabilityExtractor:
    """从语言模型提取概率分布"""
    
    def __init__(self, model_id: str = "gpt2", device: str = "cpu"):
        """
        初始化概率提取器
        
        Args:
            model_id: 模型ID或路径
            device: 设备 ('cpu' 或 'cuda')
        """
        self.model_id = model_id
        self.device = device
        
        print(f"Loading model: {model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32
        ).to(device)
        self.model.eval()
        
    @torch.no_grad()
    def extract(self, text: str) -> Tuple[List[np.ndarray], List[int]]:
        """
        提取文本的概率分布
        
        Args:
            text: 输入文本
            
        Returns:
            (概率列表, 目标token列表)
        """
        # 编码文本
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"][0]
        
        # 获取概率
        probs_list = []
        targets = []
        
        for i in range(1, len(input_ids)):
            # 获取前i个token
            context = input_ids[:i].unsqueeze(0)
            
            # 预测下一个token
            outputs = self.model(context)
            logits = outputs.logits[0, -1, :]
            probs = torch.softmax(logits, dim=-1)
            
            # 保存
            probs_list.append(probs.cpu().numpy())
            targets.append(input_ids[i].item())
        
        return probs_list, targets
    
    def save_probabilities(self, text: str, output_path: str):
        """保存概率到文件"""
        import json
        
        probs_list, targets = self.extract(text)
        
        data = {
            'text': text,
            'model_id': self.model_id,
            'probabilities': [p.tolist() for p in probs_list],
            'targets': targets,
            'tokens': self.tokenizer.encode(text)
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved probabilities to: {output_path}")
        return data

if __name__ == "__main__":
    # 测试
    extractor = ProbabilityExtractor("gpt2")
    probs, targets = extractor.extract("Hello world")
    print(f"Extracted {len(probs)} probability distributions")
