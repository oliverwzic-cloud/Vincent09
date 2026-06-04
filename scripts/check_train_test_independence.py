#!/usr/bin/env python3
"""
检查训练集与测试集是否相对独立
- 训练集：data/processed/snli_8_10_tokens_100000_sentences.jsonl（来自 snli_1.0_train）
- 测试集：data/raw/snli_1.0_test.txt 中抽取的 8-10 token 句子（与 24_compression_test 一致）
"""

import json
import sys
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def load_training_sentences():
    """加载实际用于训练的句子集合（去重）；优先使用无测试重叠版本"""
    no_overlap = ROOT / "data" / "processed" / "snli_8_10_tokens_no_test_overlap.jsonl"
    path = no_overlap if no_overlap.exists() else ROOT / "data" / "processed" / "snli_8_10_tokens_100000_sentences.jsonl"
    if not path.exists():
        print(f"Training file not found: {path}")
        return None
    sentences = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            sentences.add(data["text"].strip())
    return sentences

def load_test_sentences_8_10_tokens(tokenizer, max_sentences=10000):
    """与 24_compression_test 一致：从 snli_1.0_test.txt 抽取 8-10 token 的句子"""
    path = ROOT / "data" / "raw" / "snli_1.0_test.txt"
    if not path.exists():
        print(f"Test file not found: {path}")
        return None
    sentences = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # 标题
        for line in f:
            if len(sentences) >= max_sentences:
                break
            parts = line.strip().split("\t")
            if len(parts) < 7:
                continue
            s1, s2 = parts[5].strip(), parts[6].strip()
            for text in (s1, s2):
                if not text or text in seen:
                    continue
                try:
                    n = len(tokenizer.encode(text, add_special_tokens=False))
                except Exception:
                    continue
                if 8 <= n <= 10:
                    seen.add(text)
                    sentences.append(text)
    return set(sentences)

def main():
    print("=" * 60)
    print("Train vs Test set independence check")
    print("=" * 60)

    train_sentences = load_training_sentences()
    if train_sentences is None:
        return
    print(f"Training set unique sentences: {len(train_sentences):,}")

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    except Exception as e:
        print(f"Failed to load tokenizer: {e}")
        return

    test_sentences = load_test_sentences_8_10_tokens(tokenizer, max_sentences=10000)
    if test_sentences is None:
        return
    print(f"Test set (8-10 token) unique sentences: {len(test_sentences):,}")

    overlap = train_sentences & test_sentences
    overlap_count = len(overlap)
    test_count = len(test_sentences)

    print()
    print("Independence summary")
    print("-" * 60)
    print("Train source: snli_1.0_train.jsonl (via script 22)")
    print("Test source:  snli_1.0_test.txt (SNLI official test split)")
    print("Pair-level:   train and test use different files; (premise,hypothesis) pairs do not overlap.")
    print()
    print(f"Sentence-level overlap: {overlap_count:,} test sentences appear verbatim in training set")
    if test_count > 0:
        pct = 100.0 * overlap_count / test_count
        print(f"Overlap ratio: {pct:.2f}% of test unique sentences")
    print()

    if overlap_count == 0:
        print("Conclusion: No sentence-level overlap; train and test are independent.")
    else:
        print("Conclusion: Some sentences appear in both (same sentence can appear in different pairs in SNLI).")
        print("Suggestion: To enforce strict independence, exclude test sentences that appear in training set.")
        if overlap_count <= 5:
            print("Overlap examples:")
            for s in list(overlap)[:5]:
                print(f"  - {s[:70]}{'...' if len(s) > 70 else ''}")

if __name__ == "__main__":
    main()
