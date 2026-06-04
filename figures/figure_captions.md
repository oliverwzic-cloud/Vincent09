# Figure captions (English) — University of Sydney MSc thesis

All figures are generated from the aggregated fields `total_original_size_bytes` and `total_compressed_size_bytes` in the experiment JSON summaries under `experiments/01_baseline/`. Each bar group compares the **sum of UTF-8 byte lengths** of all evaluated sentences (original) versus the **sum of compressed byte-string lengths** returned by the prototype coder (compressed).

**Data revision (2026-05-14).** Figures that include token buckets **9–12, 13–14, 15–16, and 16–18** are driven by the decode-verified summaries `compression_test_results_20260514_130444.json`, `…130620.json`, `…130807.json`, and `…130219.json` (each \(N{=}100\), `decode_test_enabled=true`, `decode_ok=100`). These runs follow a **decoder format alignment** for multi-block hybrid bitstreams in `src/compression/hybrid_arithmetic_coder.py`. The **8–10** bucket still uses `compression_test_results_20260414_154239.json` (compression totals only; that file does not record a decode sweep).

Symbols:

- \(R\) denotes the **compression rate** computed as \(\mathrm{compressed}/\mathrm{original}\) at the aggregate level for each bucket (lower is better).

---

## Figure: `fig_total_bytes_by_token_bucket_runs.pdf/.png`

**Caption (recommended):**

**Figure X.** Total original UTF-8 payload versus total compressed byte payload across GPT-2 token-length buckets on the SNLI test split. Each bucket corresponds to an independent evaluation run with \(N{=}100\) sentences sampled under the stated token-length constraint (tokenizer: GPT-2; no special tokens added for counting). Bars report bucket-wise sums of byte sizes; \(R\) labels indicate the aggregate compression rate \(\sum_i |b_i|/\sum_i |x_i|\). For buckets **9–18** shown here, end-to-end lossless decoding verification (`--decode-test`) succeeded on **all** \(100\) sentences per bucket in the May 2026 summaries; the **8–10** bar uses an earlier compression-only summary without that decode log.

---

## Figure: `fig_total_bytes_selected_buckets_four_bars.pdf/.png`

**Caption (recommended):**

**Figure Y.** Total original UTF-8 payload versus total compressed byte payload for four representative token buckets used in the exploratory analysis. Buckets are indexed by the closest matching experimental runs (8–10, 9–12, 13–14, and 16–18 token lengths). This figure is intended for **visual comparison of aggregate byte totals**; interpret it together with per-sentence statistics. For **9–12, 13–14, and 16–18**, the underlying May 2026 JSON runs include `decode_ok=100` each; **8–10** uses the compression-only summary noted above.

---

## Footnote you may place under either figure (optional but strongly recommended)

The prototype compressor emits **fixed-size byte payloads per coding block** for short sequences; therefore, aggregate compressed totals can plateau across buckets when many sentences remain short relative to the segmentation threshold. As sequence length increases into regimes requiring multi-block encodings, compressed totals can rise even when the language model assigns higher likelihood to tokens.

---

## Figure: `fig_decode_success_rate_by_bucket.pdf/.png`

**Caption (recommended):**

**Figure Z1.** End-to-end lossless decoding success rate by token-length bucket on the SNLI test split, under the prototype implementation. A trial is successful only if the decoded token sequence and detokenized text match the original exactly. The bar labels report `decode_ok / (decode_ok + decode_fail)` for each evaluation run (here, \(N{=}100\) sentences per bucket). With the May 2026 decoder–encoder bitstream alignment, all four buckets (**9–12, 13–14, 15–16, 16–18**) reach **\(100/100\)** in the plotted summaries.

---

## Figure: `fig_mean_compression_ratio_vs_token_length_pooled.pdf/.png`

**Caption (recommended):**

**Figure Z2.** Mean per-sentence compression rate \(R_i=|b_i|/|x_i|\) as a function of exact GPT-2 tokenizer length, pooling sentences from decode-enabled evaluation runs covering \(9\)–\(18\) tokens. Error bars show the standard error of the mean across sentences at each length. This plot summarizes sentence-level behavior complementary to aggregate byte totals.

---

## Figure: `fig_box_per_sentence_compression_ratio_by_bucket.pdf/.png`

**Caption (recommended):**

**Figure Z3.** Distribution of per-sentence compression rates \(R_i\) within each token-length bucket (independent runs; \(N{=}100\) per bucket where indicated). Boxplots show median, quartiles, and outliers. Use together with Figure Z1: for **9–18** buckets in the May 2026 runs, lossless decode succeeded for every sentence, while **8–10** remains compression-only in this figure set.
