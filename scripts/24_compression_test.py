#!/usr/bin/env python3
"""
压缩测试脚本
使用微调后的GPT-2模型对测试句子进行压缩测试
"""

import os
import sys
import json
import argparse
import torch
import math
import numpy as np
from pathlib import Path
import time
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from compression.hybrid_arithmetic_coder import (
        HybridArithmeticEncoder, 
        HybridArithmeticDecoder,
        compress_with_hybrid_arithmetic_coding,
        decompress_with_hybrid_arithmetic_coding
    )
    print("Successfully imported hybrid arithmetic coding modules.")
    ARITHMETIC_CODING_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import hybrid arithmetic coding modules: {e}")
    print("Falling back to optimized arithmetic coding...")
    try:
        from compression.optimized_arithmetic_coder import (
            OptimizedArithmeticEncoder, 
            OptimizedArithmeticDecoder,
            compress_with_arithmetic_coding,
            decompress_with_arithmetic_coding
        )
        print("Successfully imported fallback arithmetic coding modules.")
        ARITHMETIC_CODING_AVAILABLE = True
    except ImportError as e2:
        print(f"Warning: Could not import any arithmetic coding modules: {e2}")
        print("Using simplified compression.")
        ARITHMETIC_CODING_AVAILABLE = False

def load_fine_tuned_model():
    """加载微调后的模型"""
    print("="*80)
    print("Loading Fine-tuned Model")
    print("="*80)
    
    model_path = Path("models/fine_tuned/gpt2-snli")
    
    if not model_path.exists():
        print(f"Error: Fine-tuned model not found at {model_path}")
        return None, None
    
    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    
    print(f"Loading model from: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(str(model_path))
    
    # 检查GPU可用性
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        model = model.cuda()
        print(f"Model moved to GPU: {device}")
        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    else:
        print("Warning: Using CPU - compression will be slow")
    
    return model, tokenizer

def extract_probabilities(model, tokenizer, text):
    """从模型中提取概率分布"""
    try:
        # 分词
        tokens = tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) == 0:
            return None, None
        
        # 准备输入
        input_ids = torch.tensor([tokens], device=model.device)
        
        # 获取模型输出
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0]  # [seq_len, vocab_size]
            
            # 转换为概率
            probs = torch.softmax(logits, dim=-1)
            
            # 提取每个位置的概率分布
            token_probs = []
            for i, token_id in enumerate(tokens):
                if i < len(probs):
                    prob_dist = probs[i].cpu().numpy()
                    # 修复逻辑：
                    # probs[i] 是给定前i个token，预测第i+1个token的概率分布
                    # 对于第i个token，我们需要的是它在位置i+1被预测的概率
                    # 但这里有个问题：我们需要的是给定前i-1个token，预测第i个token的概率
                    
                    # 正确的做法：对于第i个token，取probs[i-1]中该token的概率
                    if i == 0:
                        # 第一个token，使用更智能的初始化
                        # 基于GPT-2的词汇表大小，但给常见token更高概率
                        vocab_size = len(prob_dist)
                        if token_id in [32, 464, 257, 281]:  # 常见起始token: A, The, a, an
                            current_token_prob = 0.1  # 给常见token更高概率
                        else:
                            current_token_prob = 0.9 / (vocab_size - 4)  # 其他token共享剩余概率
                    else:
                        # 对于第i个token，取probs[i-1]中该token的概率
                        prev_prob_dist = probs[i-1].cpu().numpy()
                        current_token_prob = float(prev_prob_dist[token_id])
                    
                    # 概率平滑：防止极低概率导致信息量过大
                    min_prob = 1e-6  # 最小概率阈值
                    smoothed_prob = max(current_token_prob, min_prob)
                    
                    token_probs.append({
                        'token_id': token_id,
                        'token': tokenizer.decode([token_id]),
                        'probability': smoothed_prob
                    })
            
            return tokens, token_probs
            
    except Exception as e:
        print(f"Error extracting probabilities: {e}")
        return None, None

def compress_text(model, tokenizer, text, use_arithmetic_coding=True):
    """压缩文本
    
    Args:
        model: 微调后的GPT-2模型
        tokenizer: GPT-2分词器
        text: 要压缩的文本
        use_arithmetic_coding: 是否使用真正的算术编码
    """
    try:
        print(f"Compressing: '{text}'")
        
        # 提取概率
        tokens, token_probs = extract_probabilities(model, tokenizer, text)
        
        if not tokens or not token_probs:
            print("Failed to extract probabilities")
            return None
        
        print(f"Tokens: {len(tokens)}")
        print(f"Token details:")
        for i, prob_info in enumerate(token_probs):
            prob = prob_info['probability']
            information_bits = -math.log2(prob) if prob > 0 else float('inf')
            print(f"  {i+1}. '{prob_info['token']}' (ID: {prob_info['token_id']}, Prob: {prob:.6f}, Info: {information_bits:.2f} bits)")
        
        # 显示概率统计
        valid_probs = [p['probability'] for p in token_probs if p['probability'] > 0]
        if valid_probs:
            avg_prob = sum(valid_probs) / len(valid_probs)
            min_prob = min(valid_probs)
            max_prob = max(valid_probs)
            print(f"Probability stats: avg={avg_prob:.6f}, min={min_prob:.6f}, max={max_prob:.6f}")
        
        # 计算原始大小（以字节为单位）
        original_size = len(text.encode('utf-8'))
        
        if use_arithmetic_coding and ARITHMETIC_CODING_AVAILABLE:
            # 使用混合优化的算术编码
            print("Using hybrid arithmetic coding...")
            
            # 准备概率分布列表
            probs_list = []
            for prob_info in token_probs:
                # 创建完整的概率分布（只包含当前token的概率）
                prob_dist = np.zeros(50257)  # GPT-2词汇表大小
                prob_dist[prob_info['token_id']] = prob_info['probability']
                probs_list.append(prob_dist)
            
            # 使用混合算术编码压缩
            try:
                compressed_data, compression_info = compress_with_hybrid_arithmetic_coding(tokens, probs_list)
                compression_method = 'hybrid_arithmetic_coding'
            except:
                # 回退到标准算术编码
                compressed_data, compression_info = compress_with_arithmetic_coding(tokens, probs_list)
                compression_method = 'fallback_arithmetic_coding'
            
            # 计算实际压缩大小
            actual_compressed_size = len(compressed_data)
            
            # 计算压缩比
            compression_ratio = actual_compressed_size / original_size if original_size > 0 else 0
            
            return {
                'original_text': text,
                'original_size_bytes': original_size,
                'compressed_size_bytes': actual_compressed_size,
                'compression_ratio': compression_ratio,
                'tokens': tokens,
                'token_probs': token_probs,
                'compressed_data': compressed_data.hex(),  # 转换为十六进制字符串
                'compression_method': compression_method,
                'theoretical_bits': compression_info.get('total_bits', 0),
                'theoretical_bytes': compression_info.get('theoretical_bytes', 0),
                'total_entropy': compression_info.get('total_entropy', 0),
                'theoretical_ratio': compression_info.get('theoretical_ratio', 0),
                'compression_efficiency': compression_info.get('compression_efficiency', 0),
                'estimated_actual_bytes': compression_info.get('estimated_actual_bytes', 0)
            }
        
        else:
            # 使用简化的理论压缩（备用方案）
            print("Using simplified theoretical compression...")
            
            # 理论压缩大小 = -log2(所有token概率的乘积)
            total_log_prob = 0
            valid_probs = 0
            for prob_info in token_probs:
                prob = prob_info['probability']
                if prob > 0:
                    total_log_prob += math.log2(prob)
                    valid_probs += 1
            
            # 理论压缩大小（以位为单位）
            theoretical_bits = -total_log_prob if valid_probs > 0 else 0
            theoretical_bytes = theoretical_bits / 8
            
            # 动态计算编码开销
            if len(tokens) <= 5:
                encoding_overhead = 1.0
            elif len(tokens) <= 10:
                encoding_overhead = 1.5
            else:
                encoding_overhead = 2.0
            
            # 最终压缩大小
            compressed_size = theoretical_bytes + encoding_overhead
            compressed_size = min(compressed_size, original_size)
            
            # 计算压缩比
            compression_ratio = compressed_size / original_size if original_size > 0 else 0
            
            return {
                'original_text': text,
                'original_size_bytes': original_size,
                'compressed_size_bytes': compressed_size,
                'compression_ratio': compression_ratio,
                'tokens': tokens,
                'token_probs': token_probs,
                'compression_method': 'theoretical',
                'theoretical_bits': theoretical_bits,
                'theoretical_bytes': theoretical_bytes,
                'encoding_overhead': encoding_overhead,
                'valid_probabilities': valid_probs
            }
        
    except Exception as e:
        print(f"Error compressing text: {e}")
        import traceback
        traceback.print_exc()
        return None

def _build_sparse_probs_list(token_probs, vocab_size=50257):
    """根据 token_probs 构造与当前实现兼容的稀疏概率分布列表。"""
    probs_list = []
    for p in token_probs:
        prob_dist = np.zeros(vocab_size, dtype=np.float64)
        prob_dist[p['token_id']] = float(p['probability'])
        probs_list.append(prob_dist)
    return probs_list

def decompress_from_result(tokenizer, result, block_size=15):
    """基于 compress_text 的返回结果进行解码，并返回解码 token 序列与解码文本。"""
    if not result:
        return None, None
    if not ARITHMETIC_CODING_AVAILABLE:
        return None, None
    if 'compressed_data' not in result or 'token_probs' not in result or 'tokens' not in result:
        return None, None

    compressed_bytes = bytes.fromhex(result['compressed_data'])
    probs_list = _build_sparse_probs_list(result['token_probs'])
    num_symbols = len(result['tokens'])

    method = result.get('compression_method', '')
    if method == 'hybrid_arithmetic_coding':
        decoded_tokens = decompress_with_hybrid_arithmetic_coding(
            compressed_bytes, probs_list, num_symbols=num_symbols, block_size=block_size
        )
    elif method == 'fallback_arithmetic_coding':
        decoded_tokens = decompress_with_arithmetic_coding(compressed_bytes, probs_list)
    else:
        return None, None

    decoded_text = tokenizer.decode(decoded_tokens)
    return decoded_tokens, decoded_text

def load_training_sentences_set():
    """加载训练集句子集合（用于排除与训练集重叠的测试句）。"""
    path = Path("data/processed/snli_8_10_tokens_100000_sentences.jsonl")
    if not path.exists():
        return None
    out = set()
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            out.add(data.get('text', '').strip())
    return out

def load_test_data_from_snli_txt(file_path, tokenizer, min_tokens=8, max_tokens=10, max_sentences=100, exclude_train_overlap=False):
    """
    从 SNLI 原始 test.txt（制表符分隔）加载句子。
    格式：gold_label, sentence1_binary_parse, sentence2_binary_parse, ..., sentence1(列5), sentence2(列6)
    若 exclude_train_overlap=True，则排除与训练集完全相同的句子。
    """
    train_set = load_training_sentences_set() if exclude_train_overlap else None
    sentences = []
    seen = set()
    with open(file_path, 'r', encoding='utf-8') as f:
        next(f)  # 跳过标题行
        for line in f:
            if len(sentences) >= max_sentences:
                break
            fields = line.strip().split('\t')
            if len(fields) < 7:
                continue
            s1, s2 = fields[5].strip(), fields[6].strip()
            for text in (s1, s2):
                if not text or text in seen:
                    continue
                if train_set is not None and text in train_set:
                    continue
                try:
                    n = len(tokenizer.encode(text, add_special_tokens=False))
                except Exception:
                    continue
                if min_tokens <= n <= max_tokens:
                    seen.add(text)
                    sentences.append({'text': text, 'tokens': n})
                    if len(sentences) >= max_sentences:
                        break
    return sentences

def test_compression(
    test_file=None,
    max_sentences=100,
    exclude_train_overlap=False,
    decode_test=False,
    min_tokens=8,
    max_tokens=10,
):
    """运行压缩测试。test_file 可为 data/raw/snli_1.0_test.txt 或已处理的 .jsonl"""
    print("="*80)
    print("Compression Testing with Fine-tuned GPT-2")
    print("="*80)
    
    # 加载模型
    model, tokenizer = load_fine_tuned_model()
    if not model or not tokenizer:
        return
    
    # 默认或指定测试文件
    if test_file is None:
        test_file = Path("data/raw/snli_1.0_test.txt")
    test_file = Path(test_file)
    
    if not test_file.exists():
        print(f"Error: Test file not found: {test_file}")
        return
    
    print(f"\nLoading test data from: {test_file}")
    
    test_sentences = []
    if test_file.suffix.lower() == '.txt' and 'snli' in test_file.name.lower():
        # SNLI 原始 TSV：从 sentence1/sentence2 抽取，按 token 数过滤
        test_sentences = load_test_data_from_snli_txt(
            test_file, tokenizer,
            min_tokens=min_tokens, max_tokens=max_tokens, max_sentences=max_sentences,
            exclude_train_overlap=exclude_train_overlap
        )
        print(f"Loaded {len(test_sentences)} sentences ({min_tokens}-{max_tokens} tokens) from SNLI test file" +
              (" (excluding train overlap)" if exclude_train_overlap else ""))
    else:
        # 已处理的 JSONL（每行 {"text": "..."}）
        with open(test_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                test_sentences.append(data)
        print(f"Loaded {len(test_sentences)} test sentences from JSONL")
    
    if not test_sentences:
        print("No test sentences loaded. Exit.")
        return
    
    # 运行压缩测试
    print(f"\n" + "="*80)
    print("Running Compression Tests")
    print("="*80)
    
    results = []
    total_original_size = 0
    total_compressed_size = 0
    decode_ok = 0
    decode_fail = 0
    decode_fail_examples = []
    
    for i, sentence_data in enumerate(test_sentences, 1):
        print(f"\n--- Test {i}/{len(test_sentences)} ---")
        
        text = sentence_data['text']
        result = compress_text(model, tokenizer, text)
        
        if result:
            if decode_test:
                try:
                    decoded_tokens, decoded_text = decompress_from_result(tokenizer, result)
                    tokens_match = (decoded_tokens == result.get('tokens')) if decoded_tokens is not None else False
                    text_match = (decoded_text == result.get('original_text')) if decoded_text is not None else False
                    if tokens_match and text_match:
                        decode_ok += 1
                        print("Decode check: PASS (tokens & text match)")
                    else:
                        decode_fail += 1
                        print("Decode check: FAIL")
                        if len(decode_fail_examples) < 5:
                            decode_fail_examples.append({
                                "original_text": result.get("original_text"),
                                "decoded_text": decoded_text,
                                "tokens_match": tokens_match,
                                "text_match": text_match,
                                "original_tokens_len": len(result.get("tokens", [])),
                                "decoded_tokens_len": len(decoded_tokens) if decoded_tokens is not None else None,
                            })
                except Exception as decode_error:
                    decode_fail += 1
                    print(f"Decode check: FAIL (exception: {decode_error})")
                    if len(decode_fail_examples) < 5:
                        decode_fail_examples.append({
                            "original_text": result.get("original_text"),
                            "decoded_text": None,
                            "tokens_match": False,
                            "text_match": False,
                            "original_tokens_len": len(result.get("tokens", [])),
                            "decoded_tokens_len": None,
                            "error": str(decode_error),
                        })

            results.append(result)
            total_original_size += result['original_size_bytes']
            total_compressed_size += result['compressed_size_bytes']
            
            print(f"Original size: {result['original_size_bytes']} bytes")
            print(f"Compressed size: {result['compressed_size_bytes']:.2f} bytes")
            print(f"Compression ratio: {result['compression_ratio']:.4f}")
            print(f"Compression method: {result['compression_method']}")
            print(f"Theoretical bits: {result['theoretical_bits']:.2f}")
            
            if 'arithmetic_coding' in result['compression_method']:
                print(f"Actual compressed data size: {len(result['compressed_data'])} bytes")
                print(f"Theoretical ratio: {result['theoretical_ratio']:.4f}")
                if 'compression_efficiency' in result:
                    print(f"Compression efficiency: {result['compression_efficiency']:.4f}")
                if 'estimated_actual_bytes' in result:
                    print(f"Estimated actual bytes: {result['estimated_actual_bytes']:.2f}")
            else:
                print(f"Encoding overhead: {result.get('encoding_overhead', 0):.2f} bytes")
        else:
            print("Compression failed")
    
    # 计算总体统计
    if results:
        overall_compression_ratio = total_compressed_size / total_original_size if total_original_size > 0 else 0
        
        print(f"\n" + "="*80)
        print("Compression Test Results Summary")
        print("="*80)
        print(f"Total sentences tested: {len(results)}")
        print(f"Total original size: {total_original_size:,} bytes")
        print(f"Total compressed size: {total_compressed_size:,} bytes")
        print(f"Overall compression ratio: {overall_compression_ratio:.4f}")
        print(f"Space saved: {((total_original_size - total_compressed_size) / total_original_size * 100):.2f}%")
        
        # 保存详细结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = Path(f"experiments/01_baseline/compression_test_results_{timestamp}.json")
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        summary = {
            'timestamp': timestamp,
            'model_path': str(Path("models/fine_tuned/gpt2-snli")),
            'test_data_file': str(test_file),
            'total_sentences': len(results),
            'total_original_size_bytes': total_original_size,
            'total_compressed_size_bytes': total_compressed_size,
            'overall_compression_ratio': overall_compression_ratio,
            'space_saved_percent': ((total_original_size - total_compressed_size) / total_original_size * 100),
            'decode_test_enabled': bool(decode_test),
            'decode_ok': int(decode_ok),
            'decode_fail': int(decode_fail),
            'decode_fail_examples': decode_fail_examples,
            'individual_results': results
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\nDetailed results saved to: {results_file}")
        
        # 显示最佳和最差的压缩结果
        if len(results) > 1:
            best_result = min(results, key=lambda x: x['compression_ratio'])
            worst_result = max(results, key=lambda x: x['compression_ratio'])
            
            print(f"\nBest compression:")
            print(f"  Text: '{best_result['original_text']}'")
            print(f"  Ratio: {best_result['compression_ratio']:.4f}")
            
            print(f"\nWorst compression:")
            print(f"  Text: '{worst_result['original_text']}'")
            print(f"  Ratio: {worst_result['compression_ratio']:.4f}")

        if decode_test:
            print(f"\n" + "="*80)
            print("Decode Test Summary")
            print("="*80)
            print(f"Decode enabled: {decode_test}")
            print(f"Decode OK: {decode_ok}")
            print(f"Decode FAIL: {decode_fail}")
            if decode_fail_examples:
                print("\nSample decode failures (up to 5):")
                for ex in decode_fail_examples:
                    print(f"- Original: {ex['original_text']}")
                    print(f"  Decoded : {ex['decoded_text']}")
                    print(f"  tokens_match={ex['tokens_match']}, text_match={ex['text_match']}")
    
    else:
        print("No successful compression results")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="使用微调模型对 SNLI 测试集进行压缩测试")
    parser.add_argument(
        "--test-file",
        default="data/raw/snli_1.0_test.txt",
        help="测试数据：snli_1.0_test.txt（SNLI 原始）或已处理的 .jsonl 文件",
    )
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=100,
        help="从 SNLI 中最多抽取的句子数（仅对 .txt 有效），默认 100",
    )
    parser.add_argument(
        "--exclude-train-overlap",
        action="store_true",
        default=True,
        help="排除与训练集完全相同的句子（推荐，默认开启），保证测试集与训练集句子级独立",
    )
    parser.add_argument(
        "--no-exclude-train-overlap",
        action="store_false",
        dest="exclude_train_overlap",
        help="关闭排除训练集重叠（不推荐），允许测试集中出现训练集内的句子",
    )
    parser.add_argument(
        "--decode-test",
        action="store_true",
        default=False,
        help="对每条样本执行解码一致性测试（压缩→解码→对比 tokens 与文本），默认关闭",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=8,
        help="SNLI .txt 测试时的最小 token 数，默认 8",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=10,
        help="SNLI .txt 测试时的最大 token 数，默认 10",
    )
    args = parser.parse_args()

    print("GPT-2 Fine-tuned Model Compression Testing")
    print("="*80)
    
    # 检查GPU状态
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("GPU not available - using CPU")

    if args.min_tokens > args.max_tokens:
        print(f"Error: --min-tokens ({args.min_tokens}) cannot be greater than --max-tokens ({args.max_tokens})")
        return
    
    # 运行压缩测试（默认使用 snli_1.0_test.txt）
    test_compression(
        test_file=args.test_file,
        max_sentences=args.max_sentences,
        exclude_train_overlap=args.exclude_train_overlap,
        decode_test=args.decode_test,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
    )

if __name__ == "__main__":
    main()
