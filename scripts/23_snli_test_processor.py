#!/usr/bin/env python3
"""
SNLI测试数据处理脚本
从SNLI测试数据中提取句子，筛选8-10 tokens的句子，并选择10-15个进行压缩测试
"""

import os
import json
import csv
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

def process_snli_test_data(input_file, output_dir, tokenizer, min_tokens=8, max_tokens=10, max_sentences=15):
    """
    处理SNLI测试数据
    
    Args:
        input_file: 输入的SNLI测试文件路径
        output_dir: 输出目录
        tokenizer: GPT-2分词器
        min_tokens: 最小token数量
        max_tokens: 最大token数量
        max_sentences: 最大句子数量
    """
    print("="*80)
    print("SNLI Test Data Processing")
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
    token_stats = defaultdict(int)
    
    # 存储句子
    sentences = []
    
    print("Processing SNLI test data...")
    start_time = time.time()
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            # 跳过标题行
            next(f)
            
            for line_num, line in enumerate(f, 2):
                if line_num % 1000 == 0:
                    print(f"Processed {line_num:,} records, found {valid_sentences:,} valid sentences")
                
                try:
                    # 解析制表符分隔的数据
                    fields = line.strip().split('\t')
                    if len(fields) < 7:
                        continue
                    
                    total_records += 1
                    
                    # 提取句子1和句子2
                    sentence1 = fields[5].strip()
                    sentence2 = fields[6].strip()
                    
                    # 处理两个句子
                    for sentence, sentence_type in [(sentence1, 'sentence1'), (sentence2, 'sentence2')]:
                        if not sentence:
                            continue
                        
                        # 计算token数量
                        token_count = count_tokens(sentence, tokenizer)
                        
                        # 检查token数量范围
                        if min_tokens <= token_count <= max_tokens:
                            sentences.append({
                                'text': sentence,
                                'tokens': token_count,
                                'type': sentence_type,
                                'record_id': fields[8] if len(fields) > 8 else f'line_{line_num}',
                                'gold_label': fields[0] if len(fields) > 0 else 'unknown'
                            })
                            valid_sentences += 1
                            token_stats[token_count] += 1
                            
                            # 如果达到最大句子数，停止处理
                            if valid_sentences >= max_sentences:
                                print(f"Reached maximum sentences limit: {max_sentences}")
                                break
                    
                    # 如果达到最大句子数，跳出外层循环
                    if valid_sentences >= max_sentences:
                        break
                        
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
    print(f"Processing time: {processing_time:.1f} seconds")
    
    print(f"\nToken distribution:")
    for token_count in sorted(token_stats.keys()):
        print(f"  {token_count} tokens: {token_stats[token_count]:,} sentences")
    
    if not sentences:
        print("No valid sentences found!")
        return None
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存为JSONL格式（用于压缩测试）
    jsonl_file = output_dir / f"snli_test_{min_tokens}_{max_tokens}_tokens_{len(sentences)}_sentences.jsonl"
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for sentence_data in sentences:
            f.write(json.dumps(sentence_data, ensure_ascii=False) + '\n')
    
    # 2. 保存为纯文本格式（用于快速查看）
    txt_file = output_dir / f"snli_test_{min_tokens}_{max_tokens}_tokens_{len(sentences)}_sentences.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        for sentence_data in sentences:
            f.write(sentence_data['text'] + '\n')
    
    # 3. 保存统计信息
    stats_file = output_dir / f"snli_test_processing_stats_{timestamp}.json"
    stats = {
        'input_file': str(input_file),
        'output_dir': str(output_dir),
        'min_tokens': min_tokens,
        'max_tokens': max_tokens,
        'max_sentences': max_sentences,
        'total_records_processed': total_records,
        'valid_sentences_found': valid_sentences,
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
    print(f"\nSelected test sentences:")
    for i, sentence_data in enumerate(sentences):
        print(f"  {i+1}. [{sentence_data['tokens']} tokens] {sentence_data['text']}")
    
    return {
        'jsonl_file': jsonl_file,
        'txt_file': txt_file,
        'stats_file': stats_file,
        'sentence_count': len(sentences),
        'sentences': sentences,
        'stats': stats
    }

def main():
    """主函数"""
    print("SNLI Test Data Processor for Compression Testing")
    print("="*80)
    
    # 文件路径
    input_file = Path("data/raw/snli_1.0_test.txt")
    output_dir = Path("data/processed")
    
    # 检查输入文件
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        return
    
    # 加载分词器
    tokenizer = load_gpt2_tokenizer()
    if not tokenizer:
        return
    
    # 处理测试数据
    result = process_snli_test_data(
        input_file=input_file,
        output_dir=output_dir,
        tokenizer=tokenizer,
        min_tokens=8,
        max_tokens=10,
        max_sentences=15  # 选择15个句子进行测试
    )
    
    if result:
        print(f"\n" + "="*80)
        print("Test Data Processing Completed Successfully!")
        print("="*80)
        print(f"Ready for compression testing with {result['sentence_count']:,} sentences")
        print(f"Files saved in: {output_dir}")
    else:
        print("\nTest data processing failed!")

if __name__ == "__main__":
    main()




