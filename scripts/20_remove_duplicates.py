#!/usr/bin/env python3
"""
筛除重复句子
从筛选出的9-12 tokens句子中去除重复项
"""

import json
import os
from pathlib import Path
from collections import Counter

def remove_duplicate_sentences():
    """筛除重复句子"""
    print("="*80)
    print("Removing Duplicate Sentences")
    print("="*80)
    
    # 读取筛选后的数据
    input_file = Path("data/processed/snli_9_12_tokens_sentences.json")
    
    if not input_file.exists():
        print("Error: snli_9_12_tokens_sentences.json not found")
        print("Please run 19_filter_tokens.py first")
        return
    
    print("Loading filtered sentences...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    target_sentences = data.get('target_sentences', [])
    print(f"Original sentences: {len(target_sentences):,}")
    
    # 统计重复情况
    print("Analyzing duplicates...")
    sentence_texts = [s['sentence'] for s in target_sentences]
    sentence_counter = Counter(sentence_texts)
    
    # 统计重复信息
    unique_sentences = len(sentence_counter)
    total_sentences = len(target_sentences)
    duplicates = total_sentences - unique_sentences
    
    print(f"Total sentences: {total_sentences:,}")
    print(f"Unique sentences: {unique_sentences:,}")
    print(f"Duplicates: {duplicates:,} ({duplicates/total_sentences*100:.2f}%)")
    
    # 显示重复最多的句子
    print(f"\nMost frequent sentences:")
    for sentence, count in sentence_counter.most_common(10):
        if count > 1:
            print(f"  {count:3d}x: {sentence[:60]}{'...' if len(sentence) > 60 else ''}")
    
    # 创建去重后的句子列表
    print(f"\nCreating deduplicated dataset...")
    seen_sentences = set()
    unique_sentences_list = []
    
    for sentence_data in target_sentences:
        sentence = sentence_data['sentence']
        if sentence not in seen_sentences:
            seen_sentences.add(sentence)
            unique_sentences_list.append(sentence_data)
    
    print(f"Deduplicated sentences: {len(unique_sentences_list):,}")
    print(f"Removed: {len(target_sentences) - len(unique_sentences_list):,} duplicates")
    
    # 按token数量重新统计
    token_distribution = {}
    for sentence_data in unique_sentences_list:
        token_count = sentence_data['tokens']
        if token_count in token_distribution:
            token_distribution[token_count] += 1
        else:
            token_distribution[token_count] = 1
    
    print(f"\nDeduplicated token distribution:")
    for token_count in sorted(token_distribution.keys()):
        count = token_distribution[token_count]
        print(f"  {token_count} tokens: {count:,} sentences")
    
    # 显示去重后的句子示例
    print(f"\nUnique sentences examples:")
    for i, sentence_data in enumerate(unique_sentences_list[:10]):
        print(f"  {i+1:2d}. [{sentence_data['tokens']:2d}T] {sentence_data['sentence']}")
    
    # 保存去重后的数据
    output_dir = Path("data/processed")
    output_dir.mkdir(exist_ok=True)
    
    # 保存JSON格式
    deduplicated_file = output_dir / "snli_9_12_tokens_unique.json"
    with open(deduplicated_file, 'w', encoding='utf-8') as f:
        json.dump({
            'filter_criteria': {
                'min_tokens': 9,
                'max_tokens': 12,
                'original_count': len(target_sentences),
                'unique_count': len(unique_sentences_list),
                'duplicates_removed': len(target_sentences) - len(unique_sentences_list),
                'deduplication_rate': (len(target_sentences) - len(unique_sentences_list)) / len(target_sentences) * 100
            },
            'token_distribution': token_distribution,
            'unique_sentences': unique_sentences_list
        }, f, ensure_ascii=False, indent=2)
    
    # 保存纯文本格式
    text_file = output_dir / "snli_9_12_tokens_unique.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        for sentence_data in unique_sentences_list:
            f.write(f"{sentence_data['sentence']}\n")
    
    # 保存训练用的JSONL格式
    jsonl_file = output_dir / "snli_9_12_tokens_unique.jsonl"
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for sentence_data in unique_sentences_list:
            json.dump({
                'text': sentence_data['sentence'],
                'tokens': sentence_data['tokens'],
                'source': sentence_data['source']
            }, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"\nDeduplicated files saved:")
    print(f"  JSON: {deduplicated_file}")
    print(f"  Text: {text_file}")
    print(f"  JSONL: {jsonl_file}")
    
    # 更新训练时间预估
    print(f"\n" + "="*80)
    print("Updated Training Time Estimation")
    print("="*80)
    
    original_sentences = len(target_sentences)
    unique_sentences_count = len(unique_sentences_list)
    reduction_factor = unique_sentences_count / original_sentences
    
    print(f"Data reduction: {original_sentences:,} -> {unique_sentences_count:,} sentences")
    print(f"Reduction factor: {reduction_factor:.2f}x")
    print(f"Estimated training time (RTX 4060 Ti):")
    print(f"  Quick training (1 epoch): {0.8 * reduction_factor:.1f} hours")
    print(f"  Standard training (3 epochs): {2.4 * reduction_factor:.1f} hours")
    print(f"  High quality (5 epochs): {4.0 * reduction_factor:.1f} hours")
    
    return {
        'original_count': len(target_sentences),
        'unique_count': len(unique_sentences_list),
        'duplicates_removed': len(target_sentences) - len(unique_sentences_list),
        'deduplication_rate': (len(target_sentences) - len(unique_sentences_list)) / len(target_sentences) * 100,
        'token_distribution': token_distribution
    }

if __name__ == "__main__":
    result = remove_duplicate_sentences()
    
    if result:
        print(f"\n" + "="*80)
        print("Summary")
        print("="*80)
        print(f"Original sentences: {result['original_count']:,}")
        print(f"Unique sentences: {result['unique_count']:,}")
        print(f"Duplicates removed: {result['duplicates_removed']:,}")
        print(f"Deduplication rate: {result['deduplication_rate']:.2f}%")
        print(f"Ready for training with unique data!")
