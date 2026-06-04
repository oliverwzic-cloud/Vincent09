#!/usr/bin/env python3
"""
筛选9-12个tokens的句子
分析SNLI训练数据中符合token数量要求的句子
"""

import json
import os
from pathlib import Path
from transformers import AutoTokenizer

def filter_sentences_by_tokens():
    """筛选9-12个tokens的句子"""
    print("="*80)
    print("Filtering Sentences: 9-12 Tokens")
    print("="*80)
    
    file_path = Path("data/raw/snli_1.0_train.jsonl")
    
    if not file_path.exists():
        print("Error: snli_1.0_train.jsonl not found")
        return
    
    # 加载tokenizer
    print("Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    except:
        print("Error: Could not load tokenizer")
        return
    
    print("Analyzing sentences...")
    
    # 统计变量
    total_sentences = 0
    target_sentences = []  # 9-12 tokens的句子
    token_distribution = {}  # token数量分布
    
    # 处理文件
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            if line_num % 50000 == 0:
                print(f"Processed {line_num:,} lines...")
            
            try:
                data = json.loads(line.strip())
                
                # 处理sentence1
                if 'sentence1' in data and data['sentence1']:
                    sentence1 = data['sentence1'].strip()
                    if sentence1:
                        tokens = tokenizer.encode(sentence1)
                        token_count = len(tokens)
                        total_sentences += 1
                        
                        # 统计token分布
                        if token_count in token_distribution:
                            token_distribution[token_count] += 1
                        else:
                            token_distribution[token_count] = 1
                        
                        # 筛选9-12 tokens的句子
                        if 9 <= token_count <= 12:
                            target_sentences.append({
                                'sentence': sentence1,
                                'tokens': token_count,
                                'source': 'sentence1',
                                'line': line_num + 1
                            })
                
                # 处理sentence2
                if 'sentence2' in data and data['sentence2']:
                    sentence2 = data['sentence2'].strip()
                    if sentence2:
                        tokens = tokenizer.encode(sentence2)
                        token_count = len(tokens)
                        total_sentences += 1
                        
                        # 统计token分布
                        if token_count in token_distribution:
                            token_distribution[token_count] += 1
                        else:
                            token_distribution[token_count] = 1
                        
                        # 筛选9-12 tokens的句子
                        if 9 <= token_count <= 12:
                            target_sentences.append({
                                'sentence': sentence2,
                                'tokens': token_count,
                                'source': 'sentence2',
                                'line': line_num + 1
                            })
                            
            except json.JSONDecodeError:
                continue
    
    print(f"\nAnalysis complete!")
    print(f"Total sentences processed: {total_sentences:,}")
    print(f"Target sentences (9-12 tokens): {len(target_sentences):,}")
    print(f"Percentage: {len(target_sentences)/total_sentences*100:.2f}%")
    
    # 显示token分布
    print(f"\nToken distribution:")
    sorted_tokens = sorted(token_distribution.keys())
    for token_count in sorted_tokens:
        count = token_distribution[token_count]
        percentage = count / total_sentences * 100
        marker = " <-- TARGET" if 9 <= token_count <= 12 else ""
        print(f"  {token_count:2d} tokens: {count:6,} sentences ({percentage:5.2f}%){marker}")
    
    # 显示目标句子示例
    print(f"\nTarget sentences examples (9-12 tokens):")
    for i, sentence_data in enumerate(target_sentences[:10]):
        print(f"  {i+1:2d}. [{sentence_data['tokens']:2d}T] {sentence_data['sentence']}")
    
    # 按token数量分组统计
    print(f"\nTarget sentences by token count:")
    target_by_tokens = {}
    for sentence_data in target_sentences:
        token_count = sentence_data['tokens']
        if token_count not in target_by_tokens:
            target_by_tokens[token_count] = []
        target_by_tokens[token_count].append(sentence_data)
    
    for token_count in sorted(target_by_tokens.keys()):
        count = len(target_by_tokens[token_count])
        print(f"  {token_count} tokens: {count:,} sentences")
    
    # 保存结果
    output_dir = Path("data/processed")
    output_dir.mkdir(exist_ok=True)
    
    # 保存目标句子
    target_file = output_dir / "snli_9_12_tokens_sentences.json"
    with open(target_file, 'w', encoding='utf-8') as f:
        json.dump({
            'filter_criteria': {
                'min_tokens': 9,
                'max_tokens': 12,
                'total_processed': total_sentences,
                'target_count': len(target_sentences),
                'percentage': len(target_sentences)/total_sentences*100
            },
            'token_distribution': token_distribution,
            'target_sentences': target_sentences
        }, f, ensure_ascii=False, indent=2)
    
    # 保存纯文本文件
    text_file = output_dir / "snli_9_12_tokens_sentences.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        for sentence_data in target_sentences:
            f.write(f"{sentence_data['sentence']}\n")
    
    print(f"\nResults saved:")
    print(f"  JSON: {target_file}")
    print(f"  Text: {text_file}")
    
    return {
        'total_sentences': total_sentences,
        'target_sentences': len(target_sentences),
        'percentage': len(target_sentences)/total_sentences*100,
        'token_distribution': token_distribution,
        'target_by_tokens': target_by_tokens
    }

if __name__ == "__main__":
    result = filter_sentences_by_tokens()
    
    if result:
        print(f"\n" + "="*80)
        print("Summary")
        print("="*80)
        print(f"Total sentences: {result['total_sentences']:,}")
        print(f"Target sentences (9-12 tokens): {result['target_sentences']:,}")
        print(f"Percentage: {result['percentage']:.2f}%")
        print(f"Files saved to data/processed/")
        print(f"Ready for training with filtered data!")
