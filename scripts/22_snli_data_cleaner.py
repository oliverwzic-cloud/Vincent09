#!/usr/bin/env python3
"""
SNLI数据清洗脚本
从SNLI训练数据中筛选8-10 tokens的句子，去除重复，并创建小规模测试数据集
"""

import json
import os
from pathlib import Path
from collections import defaultdict
import time
from datetime import datetime

def load_gpt2_tokenizer():
    """加载GPT-2分词器"""
    try:
        from transformers import AutoTokenizer
        print("Loading GPT-2 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("GPT-2 tokenizer loaded successfully")
        return tokenizer
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return None

def count_tokens(text, tokenizer):
    """计算文本的token数量"""
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except Exception as e:
        print(f"Warning: Error tokenizing text '{text[:50]}...': {e}")
        return 0

def clean_and_filter_snli_data(input_file, output_dir, tokenizer, min_tokens=8, max_tokens=10, max_sentences=10000):
    """
    清洗和筛选SNLI数据
    
    Args:
        input_file: 输入的SNLI文件路径
        output_dir: 输出目录
        tokenizer: GPT-2分词器
        min_tokens: 最小token数量
        max_tokens: 最大token数量
        max_sentences: 最大句子数量（用于测试）
    """
    print("="*80)
    print("SNLI Data Cleaning and Filtering")
    print("="*80)
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print(f"Token range: {min_tokens}-{max_tokens}")
    print(f"Max sentences for test: {max_sentences}")
    print("="*80)
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计变量
    total_records = 0
    valid_sentences = 0
    duplicate_count = 0
    token_stats = defaultdict(int)
    
    # 存储句子
    sentences = set()  # 用于去重
    sentence_list = []  # 保持顺序
    
    print("Processing SNLI data...")
    start_time = time.time()
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line_num % 50000 == 0:
                    print(f"Processed {line_num:,} records, found {valid_sentences:,} valid sentences")
                
                try:
                    data = json.loads(line.strip())
                    total_records += 1
                    
                    # 处理两个句子
                    for sentence_key in ['sentence1', 'sentence2']:
                        if sentence_key in data:
                            sentence = data[sentence_key].strip()
                            
                            # 跳过空句子
                            if not sentence:
                                continue
                            
                            # 计算token数量
                            token_count = count_tokens(sentence, tokenizer)
                            
                            # 检查token数量范围
                            if min_tokens <= token_count <= max_tokens:
                                # 检查是否重复
                                if sentence not in sentences:
                                    sentences.add(sentence)
                                    sentence_list.append({
                                        'text': sentence,
                                        'tokens': token_count,
                                        'source': sentence_key,
                                        'record_id': data.get('pairID', f'line_{line_num}')
                                    })
                                    valid_sentences += 1
                                    token_stats[token_count] += 1
                                    
                                    # 如果达到最大句子数，停止处理
                                    if valid_sentences >= max_sentences:
                                        print(f"Reached maximum sentences limit: {max_sentences}")
                                        break
                                else:
                                    duplicate_count += 1
                    
                    # 如果达到最大句子数，跳出外层循环
                    if valid_sentences >= max_sentences:
                        break
                        
                except json.JSONDecodeError as e:
                    print(f"Warning: JSON decode error at line {line_num}: {e}")
                    continue
                except Exception as e:
                    print(f"Warning: Error processing line {line_num}: {e}")
                    continue
    
    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None
    
    processing_time = time.time() - start_time
    
    print(f"\n" + "="*80)
    print("Processing Results")
    print("="*80)
    print(f"Total records processed: {total_records:,}")
    print(f"Valid sentences found: {valid_sentences:,}")
    print(f"Duplicate sentences: {duplicate_count:,}")
    print(f"Processing time: {processing_time:.1f} seconds")
    
    print(f"\nToken distribution:")
    for token_count in sorted(token_stats.keys()):
        print(f"  {token_count} tokens: {token_stats[token_count]:,} sentences")
    
    if not sentence_list:
        print("No valid sentences found!")
        return None
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存为JSONL格式（用于训练）
    jsonl_file = output_dir / f"snli_{min_tokens}_{max_tokens}_tokens_{len(sentence_list)}_sentences.jsonl"
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for sentence_data in sentence_list:
            f.write(json.dumps(sentence_data, ensure_ascii=False) + '\n')
    
    # 2. 保存为纯文本格式（用于快速查看）
    txt_file = output_dir / f"snli_{min_tokens}_{max_tokens}_tokens_{len(sentence_list)}_sentences.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        for sentence_data in sentence_list:
            f.write(sentence_data['text'] + '\n')
    
    # 3. 保存统计信息
    stats_file = output_dir / f"snli_cleaning_stats_{timestamp}.json"
    stats = {
        'input_file': str(input_file),
        'output_dir': str(output_dir),
        'min_tokens': min_tokens,
        'max_tokens': max_tokens,
        'max_sentences': max_sentences,
        'total_records_processed': total_records,
        'valid_sentences_found': valid_sentences,
        'duplicate_sentences': duplicate_count,
        'processing_time_seconds': processing_time,
        'token_distribution': dict(token_stats),
        'timestamp': timestamp,
        'output_files': {
            'jsonl': str(jsonl_file),
            'txt': str(txt_file),
            'stats': str(stats_file)
        }
    }
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"\n" + "="*80)
    print("Output Files")
    print("="*80)
    print(f"JSONL file: {jsonl_file}")
    print(f"Text file: {txt_file}")
    print(f"Stats file: {stats_file}")
    
    # 显示样本句子
    print(f"\nSample sentences:")
    for i, sentence_data in enumerate(sentence_list[:10]):
        print(f"  {i+1}. [{sentence_data['tokens']} tokens] {sentence_data['text']}")
    
    return {
        'jsonl_file': jsonl_file,
        'txt_file': txt_file,
        'stats_file': stats_file,
        'sentence_count': len(sentence_list),
        'stats': stats
    }

def main():
    """主函数"""
    print("SNLI Data Cleaner for GPT-2 Fine-tuning")
    print("="*80)
    
    # 文件路径
    input_file = Path("data/raw/snli_1.0_train.jsonl")
    output_dir = Path("data/processed")
    
    # 检查输入文件
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        return
    
    # 加载分词器
    tokenizer = load_gpt2_tokenizer()
    if not tokenizer:
        return
    
    # 清洗数据
    result = clean_and_filter_snli_data(
        input_file=input_file,
        output_dir=output_dir,
        tokenizer=tokenizer,
        min_tokens=8,
        max_tokens=10,
        max_sentences=100000  # 处理100,000个句子用于大规模训练
    )
    
    if result:
        print(f"\n" + "="*80)
        print("Data Cleaning Completed Successfully!")
        print("="*80)
        print(f"Ready for GPU training test with {result['sentence_count']:,} sentences")
        print(f"Files saved in: {output_dir}")
    else:
        print("\nData cleaning failed!")

if __name__ == "__main__":
    main()
