#!/usr/bin/env python3
"""
从 compression_test_results_*.json 中读取每条样本的 compressed_data(hex) 与 token_probs，
调用解码器还原 token，并用 tokenizer decode 成文本，生成“可读的解码对照报告”。

用途（答辩展示）：
- 证明压缩输出是二进制码流（hex）
- 证明能够从码流解回 token/text（端到端正确性）
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np

# 让脚本能 import src 下模块
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from transformers import AutoTokenizer

try:
    from compression.hybrid_arithmetic_coder import decompress_with_hybrid_arithmetic_coding
except Exception as e:
    raise RuntimeError(f"Failed to import hybrid decoder: {e}")


VOCAB_SIZE = 50257  # GPT-2 vocab size


def build_probs_list_from_token_probs(token_probs):
    """
    复现 scripts/24_compression_test.py 的 probs_list 构造方式：
    每个位置一个长度为 vocab 的分布，只有当前 token_id 的概率非零。
    """
    probs_list = []
    for p in token_probs:
        dist = np.zeros(VOCAB_SIZE, dtype=np.float64)
        tid = int(p["token_id"])
        prob = float(p["probability"])
        if 0 <= tid < VOCAB_SIZE:
            dist[tid] = prob
        probs_list.append(dist)
    return probs_list


def normalize_text(s: str) -> str:
    return " ".join(s.strip().split())


def main():
    parser = argparse.ArgumentParser(description="Verify decoding from compression results JSON")
    parser.add_argument(
        "--results",
        required=True,
        help="结果文件路径，例如 experiments/01_baseline/compression_test_results_20260318_171951.json",
    )
    parser.add_argument(
        "--out",
        default="",
        help="输出报告路径（默认写到 experiments/01_baseline/decoding_verification_<timestamp>.json）",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    model_path = Path(payload.get("model_path", "models/fine_tuned/gpt2-snli"))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    items = payload.get("individual_results", [])
    report_items = []

    token_match_ok = 0
    text_match_ok = 0
    decoded_ok = 0

    for idx, item in enumerate(items, 1):
        method = item.get("compression_method", "")
        original_text = item.get("original_text", "")
        original_tokens = item.get("tokens", [])
        token_probs = item.get("token_probs", [])
        compressed_hex = item.get("compressed_data", "")

        row = {
            "index": idx,
            "compression_method": method,
            "original_text": original_text,
            "original_tokens": original_tokens,
            "compressed_hex": compressed_hex,
        }

        if not compressed_hex or not token_probs or not original_tokens:
            row.update(
                {
                    "decoded": False,
                    "reason": "missing compressed_data/token_probs/tokens",
                }
            )
            report_items.append(row)
            continue

        try:
            data_bytes = bytes.fromhex(compressed_hex)
        except Exception as e:
            row.update({"decoded": False, "reason": f"invalid hex: {e}"})
            report_items.append(row)
            continue

        probs_list = build_probs_list_from_token_probs(token_probs)
        try:
            decoded_tokens = decompress_with_hybrid_arithmetic_coding(
                data_bytes, probs_list, num_symbols=len(original_tokens)
            )
        except Exception as e:
            row.update({"decoded": False, "reason": f"decode failed: {e}"})
            report_items.append(row)
            continue

        decoded_text = tokenizer.decode(decoded_tokens, clean_up_tokenization_spaces=False)

        token_match = list(decoded_tokens) == list(original_tokens)
        text_match = normalize_text(decoded_text) == normalize_text(original_text)

        decoded_ok += 1
        token_match_ok += 1 if token_match else 0
        text_match_ok += 1 if text_match else 0

        row.update(
            {
                "decoded": True,
                "decoded_tokens": decoded_tokens,
                "decoded_text": decoded_text,
                "token_match": token_match,
                "text_match_normalized": text_match,
            }
        )
        report_items.append(row)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = results_path.parent / f"decoding_verification_{timestamp}.json"

    out_payload = {
        "source_results": str(results_path),
        "model_path": str(model_path),
        "total_items": len(items),
        "decoded_items": decoded_ok,
        "token_match_ok": token_match_ok,
        "text_match_ok_normalized": text_match_ok,
        "items": report_items,
    }
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote verification report: {out_path}")
    print(f"Decoded items: {decoded_ok}/{len(items)}")
    print(f"Token exact match: {token_match_ok}/{decoded_ok}")
    print(f"Text match (normalized): {text_match_ok}/{decoded_ok}")


if __name__ == "__main__":
    main()

