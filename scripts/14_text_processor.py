#!/usr/bin/env python3
"""
文本库清洗和筛选工具
用于处理原始文本数据，提取适合压缩测试的文本片段
"""

import os
import re
import json
from pathlib import Path
from typing import List, Dict, Tuple
import argparse

class TextProcessor:
    def __init__(self, input_dir: str = "data/raw", output_dir: str = "data/processed"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 文本质量评估标准
        self.min_length = 50  # 最小字符数
        self.max_length = 5000  # 最大字符数
        self.min_words = 10  # 最小单词数
        
    def clean_text(self, text: str) -> str:
        """清洗文本，去除无用字符和格式"""
        # 去除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 去除特殊字符但保留标点
        text = re.sub(r'[^\w\s.,!?;:\-()\'"\[\]{}]', '', text)
        
        # 去除多余的标点符号
        text = re.sub(r'\.{3,}', '...', text)
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)
        
        return text.strip()
    
    def assess_text_quality(self, text: str) -> Dict:
        """评估文本质量"""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        # 计算各种指标
        metrics = {
            'length': len(text),
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
            'has_punctuation': bool(re.search(r'[.!?]', text)),
            'has_capitalization': bool(re.search(r'[A-Z]', text)),
            'repetition_ratio': self._calculate_repetition_ratio(text),
            'readability_score': self._calculate_readability(text)
        }
        
        # 质量评分 (0-100)
        quality_score = self._calculate_quality_score(metrics)
        metrics['quality_score'] = quality_score
        
        return metrics
    
    def _calculate_repetition_ratio(self, text: str) -> float:
        """计算文本重复率"""
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        
        unique_words = set(words)
        return 1.0 - (len(unique_words) / len(words))
    
    def _calculate_readability(self, text: str) -> float:
        """简单的可读性评分"""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        if not words or not sentences:
            return 0.0
        
        # 简化的Flesch可读性公式
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables = sum(self._count_syllables(word) for word in words) / len(words)
        
        readability = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables)
        return max(0, min(100, readability))
    
    def _count_syllables(self, word: str) -> int:
        """估算单词音节数"""
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                syllable_count += 1
            prev_was_vowel = is_vowel
        
        # 处理以e结尾的单词
        if word.endswith('e') and syllable_count > 1:
            syllable_count -= 1
        
        return max(1, syllable_count)
    
    def _calculate_quality_score(self, metrics: Dict) -> int:
        """计算文本质量评分"""
        score = 0
        
        # 长度评分 (0-30分)
        if self.min_length <= metrics['length'] <= self.max_length:
            score += 30
        elif metrics['length'] < self.min_length:
            score += int(30 * metrics['length'] / self.min_length)
        else:
            score += int(30 * self.max_length / metrics['length'])
        
        # 单词数评分 (0-20分)
        if metrics['word_count'] >= self.min_words:
            score += 20
        
        # 句子结构评分 (0-20分)
        if metrics['sentence_count'] > 0:
            score += 10
        if metrics['has_punctuation']:
            score += 5
        if metrics['has_capitalization']:
            score += 5
        
        # 可读性评分 (0-15分)
        if metrics['readability_score'] > 60:
            score += 15
        elif metrics['readability_score'] > 30:
            score += 10
        else:
            score += 5
        
        # 重复率评分 (0-15分，重复率越低越好)
        if metrics['repetition_ratio'] < 0.3:
            score += 15
        elif metrics['repetition_ratio'] < 0.5:
            score += 10
        else:
            score += 5
        
        return min(100, score)
    
    def extract_text_segments(self, text: str, segment_length: int = 500) -> List[Dict]:
        """提取文本片段"""
        segments = []
        sentences = re.split(r'[.!?]+', text)
        
        current_segment = ""
        segment_id = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 如果添加这个句子会超过长度限制，保存当前片段
            if len(current_segment) + len(sentence) > segment_length and current_segment:
                metrics = self.assess_text_quality(current_segment)
                if metrics['quality_score'] >= 60:  # 只保留高质量片段
                    segments.append({
                        'id': f"segment_{segment_id}",
                        'text': current_segment.strip(),
                        'metrics': metrics
                    })
                    segment_id += 1
                current_segment = sentence
            else:
                current_segment += " " + sentence if current_segment else sentence
        
        # 处理最后一个片段
        if current_segment:
            metrics = self.assess_text_quality(current_segment)
            if metrics['quality_score'] >= 60:
                segments.append({
                    'id': f"segment_{segment_id}",
                    'text': current_segment.strip(),
                    'metrics': metrics
                })
        
        return segments
    
    def process_file(self, file_path: Path) -> Dict:
        """处理单个文件"""
        print(f"Processing file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                with open(file_path, 'r', encoding='gbk') as f:
                    content = f.read()
            except:
                with open(file_path, 'r', encoding='latin-1') as f:
                    content = f.read()
        
        # 清洗文本
        cleaned_content = self.clean_text(content)
        
        # 提取片段
        segments = self.extract_text_segments(cleaned_content)
        
        # 按质量排序
        segments.sort(key=lambda x: x['metrics']['quality_score'], reverse=True)
        
        return {
            'file_name': file_path.name,
            'original_length': len(content),
            'cleaned_length': len(cleaned_content),
            'segments_count': len(segments),
            'segments': segments
        }
    
    def process_all_files(self) -> Dict:
        """处理所有文件"""
        results = {
            'processed_files': [],
            'total_segments': 0,
            'high_quality_segments': [],
            'summary': {}
        }
        
        # 查找所有文本文件
        text_files = list(self.input_dir.glob("*.txt"))
        
        if not text_files:
            print(f"No .txt files found in {self.input_dir}")
            return results
        
        print(f"Found {len(text_files)} text files")
        
        for file_path in text_files:
            file_result = self.process_file(file_path)
            results['processed_files'].append(file_result)
            results['total_segments'] += file_result['segments_count']
            
            # 收集高质量片段
            for segment in file_result['segments']:
                if segment['metrics']['quality_score'] >= 80:
                    results['high_quality_segments'].append(segment)
        
        # 生成摘要
        results['summary'] = {
            'files_processed': len(text_files),
            'total_segments': results['total_segments'],
            'high_quality_count': len(results['high_quality_segments']),
            'avg_quality_score': sum(s['metrics']['quality_score'] for s in results['high_quality_segments']) / len(results['high_quality_segments']) if results['high_quality_segments'] else 0
        }
        
        return results
    
    def save_results(self, results: Dict):
        """保存处理结果"""
        # 保存完整结果
        with open(self.output_dir / "text_processing_results.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 保存高质量片段
        high_quality = results['high_quality_segments']
        if high_quality:
            # 按质量排序
            high_quality.sort(key=lambda x: x['metrics']['quality_score'], reverse=True)
            
            # 保存为单独的文本文件
            for i, segment in enumerate(high_quality[:10]):  # 保存前10个最佳片段
                output_file = self.output_dir / f"high_quality_segment_{i+1}.txt"
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(segment['text'])
            
            # 保存合并的高质量文本
            combined_text = "\n\n".join(segment['text'] for segment in high_quality[:5])
            with open(self.output_dir / "best_segments_combined.txt", 'w', encoding='utf-8') as f:
                f.write(combined_text)
        
        print(f"Results saved to {self.output_dir}")
        print(f"Processed {results['summary']['files_processed']} files")
        print(f"Generated {results['summary']['total_segments']} text segments")
        print(f"High quality segments: {results['summary']['high_quality_count']}")
        print(f"Average quality score: {results['summary']['avg_quality_score']:.1f}")

def main():
    parser = argparse.ArgumentParser(description="文本库清洗和筛选工具")
    parser.add_argument("--input-dir", default="data/raw", help="输入目录")
    parser.add_argument("--output-dir", default="data/processed", help="输出目录")
    parser.add_argument("--min-quality", type=int, default=80, help="最低质量评分")
    
    args = parser.parse_args()
    
    processor = TextProcessor(args.input_dir, args.output_dir)
    results = processor.process_all_files()
    processor.save_results(results)

if __name__ == "__main__":
    main()
