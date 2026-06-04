#!/usr/bin/env python3
"""
从训练集中去除与测试集重叠的句子，确保训练/测试集句子级无重叠。
- 输入：data/raw/snli_1.0_test.txt 中所有 sentence1、sentence2
- 训练集：data/processed/snli_8_10_tokens_100000_sentences.jsonl
- 输出：data/processed/snli_8_10_tokens_no_test_overlap.jsonl（仅保留未在测试集中出现的句子）
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_test_sentences():
    """从 snli_1.0_test.txt 抽取所有 sentence1、sentence2（去重）。"""
    path = ROOT / "data" / "raw" / "snli_1.0_test.txt"
    if not path.exists():
        print(f"Test file not found: {path}")
        return None
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 7:
                continue
            s1, s2 = parts[5].strip(), parts[6].strip()
            if s1:
                seen.add(s1)
            if s2:
                seen.add(s2)
    return seen

def main():
    print("=" * 60)
    print("Remove train-test sentence overlap")
    print("=" * 60)

    test_sentences = load_test_sentences()
    if test_sentences is None:
        return
    print(f"Test set unique sentences (from snli_1.0_test.txt): {len(test_sentences):,}")

    train_path = ROOT / "data" / "processed" / "snli_8_10_tokens_100000_sentences.jsonl"
    if not train_path.exists():
        print(f"Training file not found: {train_path}")
        return

    out_path = ROOT / "data" / "processed" / "snli_8_10_tokens_no_test_overlap.jsonl"
    kept = 0
    removed = 0
    removed_examples = []

    with open(train_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            data = json.loads(line.strip())
            text = data.get("text", "").strip()
            if text in test_sentences:
                removed += 1
                if len(removed_examples) < 5:
                    removed_examples.append(text[:60] + ("..." if len(text) > 60 else ""))
            else:
                fout.write(line)
                kept += 1

    print(f"Training sentences kept (no overlap with test): {kept:,}")
    print(f"Training sentences removed (overlap with test): {removed:,}")
    print(f"Output: {out_path}")
    if removed_examples:
        print("Removed examples:")
        for s in removed_examples:
            print(f"  - {s}")
    print()
    print("Done. Use this file for training to ensure no sentence overlap with test.")

if __name__ == "__main__":
    main()
