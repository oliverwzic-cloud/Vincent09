#!/usr/bin/env python3
"""
SNLI数据集处理脚本
专门处理SNLI数据集，筛选出适合压缩测试的句子（约10个tokens）
"""

import os
import re
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
import argparse
from transformers import AutoTokenizer

class SNLIProcessor:
    def __init__(self, input_file: str = "data/raw/snli_1.0_test.txt", output_dir: str = "data/processed"):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 加载tokenizer来准确计算token数量
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        except:
            print("Warning: Could not load tokenizer, using simple word counting")
            self.tokenizer = None
        
        # 目标token数量范围
        self.target_tokens_min = 8
        self.target_tokens_max = 12
        
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # 简单的单词计数作为fallback
            return len(text.split())
    
    def clean_sentence(self, sentence: str) -> str:
        """清洗句子"""
        # 去除多余的空白
        sentence = re.sub(r'\s+', ' ', sentence.strip())
        
        # 确保句子以标点结尾
        if not re.search(r'[.!?]$', sentence):
            sentence += '.'
        
        return sentence
    
    def assess_sentence_quality(self, sentence: str) -> Dict:
        """评估句子质量"""
        tokens = self.count_tokens(sentence)
        words = sentence.split()
        
        # 基本指标
        metrics = {
            'sentence': sentence,
            'token_count': tokens,
            'word_count': len(words),
            'length': len(sentence),
            'has_punctuation': bool(re.search(r'[.!?]', sentence)),
            'has_capitalization': bool(re.search(r'[A-Z]', sentence)),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'repetition_ratio': self._calculate_repetition_ratio(sentence)
        }
        
        # 质量评分
        quality_score = self._calculate_quality_score(metrics)
        metrics['quality_score'] = quality_score
        
        return metrics
    
    def _calculate_repetition_ratio(self, text: str) -> float:
        """计算重复率"""
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        
        unique_words = set(words)
        return 1.0 - (len(unique_words) / len(words))
    
    def _calculate_quality_score(self, metrics: Dict) -> int:
        """计算质量评分"""
        score = 0
        
        # Token数量评分 (40分)
        if self.target_tokens_min <= metrics['token_count'] <= self.target_tokens_max:
            score += 40
        elif metrics['token_count'] < self.target_tokens_min:
            score += int(40 * metrics['token_count'] / self.target_tokens_min)
        else:
            score += int(40 * self.target_tokens_max / metrics['token_count'])
        
        # 句子结构评分 (30分)
        if metrics['has_punctuation']:
            score += 15
        if metrics['has_capitalization']:
            score += 10
        if metrics['word_count'] >= 5:
            score += 5
        
        # 重复率评分 (20分，重复率越低越好)
        if metrics['repetition_ratio'] < 0.2:
            score += 20
        elif metrics['repetition_ratio'] < 0.4:
            score += 15
        else:
            score += 10
        
        # 长度评分 (10分)
        if 20 <= metrics['length'] <= 100:
            score += 10
        elif metrics['length'] < 20:
            score += int(10 * metrics['length'] / 20)
        else:
            score += int(10 * 100 / metrics['length'])
        
        return min(100, score)
    
    def process_snli_file(self) -> Dict:
        """处理SNLI文件"""
        print(f"Processing SNLI file: {self.input_file}")
        
        if not self.input_file.exists():
            print(f"Error: File {self.input_file} not found")
            return {}
        
        # 读取文件
        try:
            # 使用pandas读取TSV文件
            df = pd.read_csv(self.input_file, sep='\t', on_bad_lines='skip')
            print(f"Loaded {len(df)} rows from SNLI file")
        except Exception as e:
            print(f"Error reading file: {e}")
            return {}
        
        # 提取句子
        sentences = []
        
        # 从sentence1和sentence2列提取句子
        for idx, row in df.iterrows():
            if pd.notna(row.get('sentence1')):
                sentences.append(row['sentence1'])
            if pd.notna(row.get('sentence2')):
                sentences.append(row['sentence2'])
        
        print(f"Extracted {len(sentences)} sentences")
        
        # 处理每个句子
        processed_sentences = []
        target_sentences = []
        
        for sentence in sentences:
            # 清洗句子
            cleaned = self.clean_sentence(sentence)
            
            # 评估质量
            metrics = self.assess_sentence_quality(cleaned)
            
            processed_sentences.append(metrics)
            
            # 筛选目标token数量的句子
            if self.target_tokens_min <= metrics['token_count'] <= self.target_tokens_max:
                target_sentences.append(metrics)
        
        # 按质量排序
        target_sentences.sort(key=lambda x: x['quality_score'], reverse=True)
        
        return {
            'total_sentences': len(processed_sentences),
            'target_sentences': len(target_sentences),
            'processed_sentences': processed_sentences,
            'target_sentences': target_sentences,
            'summary': self._generate_summary(processed_sentences, target_sentences)
        }
    
    def _generate_summary(self, all_sentences: List[Dict], target_sentences: List[Dict]) -> Dict:
        """生成处理摘要"""
        if not all_sentences:
            return {}
        
        # 统计token分布
        token_counts = [s['token_count'] for s in all_sentences]
        target_token_counts = [s['token_count'] for s in target_sentences]
        
        summary = {
            'total_sentences': len(all_sentences),
            'target_sentences': len(target_sentences),
            'avg_tokens_all': sum(token_counts) / len(token_counts),
            'avg_tokens_target': sum(target_token_counts) / len(target_token_counts) if target_token_counts else 0,
            'min_tokens': min(token_counts),
            'max_tokens': max(token_counts),
            'avg_quality_score': sum(s['quality_score'] for s in target_sentences) / len(target_sentences) if target_sentences else 0
        }
        
        return summary
    
    def save_results(self, results: Dict):
        """保存处理结果"""
        if not results:
            print("No results to save")
            return
        
        # 保存完整结果
        with open(self.output_dir / "snli_processing_results.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 保存目标句子
        target_sentences = results.get('target_sentences', [])
        if target_sentences:
            # 保存前50个最佳句子
            best_sentences = target_sentences[:50]
            
            # 保存为单独的文本文件
            for i, sentence_data in enumerate(best_sentences[:10]):
                output_file = self.output_dir / f"snli_sentence_{i+1}.txt"
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(sentence_data['sentence'])
            
            # 保存合并的文本
            combined_text = "\n\n".join(s['sentence'] for s in best_sentences[:20])
            with open(self.output_dir / "snli_best_sentences.txt", 'w', encoding='utf-8') as f:
                f.write(combined_text)
            
            # 保存用于测试的单个句子
            test_sentence = best_sentences[0]['sentence']
            with open(self.output_dir / "snli_test_sentence.txt", 'w', encoding='utf-8') as f:
                f.write(test_sentence)
        
        # 打印摘要
        summary = results.get('summary', {})
        print(f"\n=== Processing Results Summary ===")
        print(f"Total sentences: {summary.get('total_sentences', 0)}")
        print(f"Target sentences: {summary.get('target_sentences', 0)}")
        print(f"Average tokens: {summary.get('avg_tokens_target', 0):.1f}")
        print(f"Average quality score: {summary.get('avg_quality_score', 0):.1f}")
        print(f"Token range: {summary.get('min_tokens', 0)}-{summary.get('max_tokens', 0)}")
        
        if target_sentences:
            print(f"\n=== Best Sentence Examples ===")
            for i, sentence in enumerate(target_sentences[:3]):
                print(f"{i+1}. {sentence['sentence']} (tokens: {sentence['token_count']}, quality: {sentence['quality_score']})")

def main():
    parser = argparse.ArgumentParser(description="SNLI数据集处理工具")
    parser.add_argument("--input-file", default="data/raw/snli_1.0_test.txt", help="输入文件路径")
    parser.add_argument("--output-dir", default="data/processed", help="输出目录")
    parser.add_argument("--min-tokens", type=int, default=8, help="最小token数")
    parser.add_argument("--max-tokens", type=int, default=12, help="最大token数")
    
    args = parser.parse_args()
    
    processor = SNLIProcessor(args.input_file, args.output_dir)
    processor.target_tokens_min = args.min_tokens
    processor.target_tokens_max = args.max_tokens
    
    results = processor.process_snli_file()
    processor.save_results(results)

if __name__ == "__main__":
    main()
