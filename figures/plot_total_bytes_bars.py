"""
Generate publication-style bar charts for thesis figures.

Data sources: experiments/01_baseline/compression_test_results_*.json
We use the top-level summary fields:
  - total_original_size_bytes
  - total_compressed_size_bytes
  - total_sentences
  - decode_test_enabled (optional)
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Run:
    label: str
    path: Path
    note: str = ""


def _load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _set_academic_style() -> None:
    # Close to many thesis requirements; user can tweak if needed.
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_grouped_bars(
    runs: list[Run],
    title: str,
    outfile_stem: str,
    y_label: str = "Total size (bytes)",
    x_label: str = "Token-length bucket (GPT-2 tokenizer)",
) -> None:
    labels = [r.label for r in runs]

    orig = []
    comp = []
    ratios = []
    n_sent = []

    for r in runs:
        d = _load_summary(r.path)
        o = int(d["total_original_size_bytes"])
        c = int(d["total_compressed_size_bytes"])
        orig.append(o)
        comp.append(c)
        ratios.append(c / o if o > 0 else float("nan"))
        n_sent.append(int(d.get("total_sentences", -1)))

    x = range(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)

    b1 = ax.bar(
        [i - width / 2 for i in x],
        orig,
        width=width,
        label="Total original size (UTF-8 bytes)",
        color="#b8b8b8",
        edgecolor="#333333",
        linewidth=0.6,
    )
    b2 = ax.bar(
        [i + width / 2 for i in x],
        comp,
        width=width,
        label="Total compressed size (bytes)",
        color="#4c72b0",
        edgecolor="#333333",
        linewidth=0.6,
    )

    ax.set_xticks(list(x), labels, rotation=0)
    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)
    ax.set_title(title)

    # Annotate compression rates above pairs (academic readers like explicit ratios).
    ymax = max(max(orig), max(comp), 1) * 1.12
    ax.set_ylim(0, ymax)

    for i in x:
        ax.text(
            i,
            ymax * 0.02,
            f"R={ratios[i]:.3f}\n(n={n_sent[i]})",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#111111",
        )

    ax.legend(frameon=False, loc="upper left")

    stem = OUT_DIR / outfile_stem
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)


def _savefig(fig: plt.Figure, stem: str) -> None:
    stem_path = OUT_DIR / stem
    fig.savefig(stem_path.with_suffix(".pdf"))
    fig.savefig(stem_path.with_suffix(".png"))
    plt.close(fig)


def plot_decode_success_bars(runs: list[Run], outfile_stem: str) -> None:
    labels = [r.label for r in runs]
    rates = []
    ok_list = []
    fail_list = []

    for r in runs:
        d = _load_summary(r.path)
        ok = int(d.get("decode_ok", 0) or 0)
        fail = int(d.get("decode_fail", 0) or 0)
        total = ok + fail
        rates.append(ok / total if total > 0 else float("nan"))
        ok_list.append(ok)
        fail_list.append(fail)

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    x = range(len(labels))
    bars = ax.bar(
        list(x),
        rates,
        color="#2ca02c",
        edgecolor="#333333",
        linewidth=0.6,
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Lossless decode success rate")
    ax.set_xlabel("Token-length bucket (GPT-2 tokenizer)")
    ax.set_title("End-to-end lossless decoding verification by bucket (exact token & text match)")

    for i, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() / 2,
            min(b.get_height() + 0.03, 1.02),
            f"{ok_list[i]}/{ok_list[i] + fail_list[i]}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(list(x), labels, rotation=0)
    _savefig(fig, outfile_stem)
    print(f"[fig] wrote {outfile_stem}.pdf/.png")


def plot_mean_compression_ratio_vs_token_length(
    run_paths: list[Path],
    outfile_stem: str,
    min_len: int = 9,
    max_len: int = 18,
) -> None:
    """
    Pool individual_results across runs (typically decode-enabled sweeps for 9–18 range).
    For each exact token length L, plot mean per-sentence compression_ratio.
    """
    by_len: dict[int, list[float]] = defaultdict(list)

    for p in run_paths:
        d = _load_summary(p)
        for item in d.get("individual_results", []):
            L = len(item.get("tokens", []))
            if min_len <= L <= max_len:
                by_len[L].append(float(item["compression_ratio"]))

    lengths = sorted(by_len.keys())
    means = []
    sems = []
    for L in lengths:
        vals = by_len[L]
        m = statistics.fmean(vals)
        means.append(m)
        if len(vals) > 1:
            sd = statistics.stdev(vals)
            sems.append(sd / (len(vals) ** 0.5))
        else:
            sems.append(0.0)

    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    ax.errorbar(
        lengths,
        means,
        yerr=sems,
        fmt="-o",
        color="#1f77b4",
        ecolor="#999999",
        elinewidth=0.8,
        capsize=3,
        markersize=5,
        markeredgecolor="#333333",
        markeredgewidth=0.6,
    )
    ax.set_xlabel("Sentence length (tokens)")
    ax.set_ylabel(r"Mean per-sentence compression rate $R_i=|b_i|/|x_i|$")
    ax.set_title("Per-sentence compression rate vs. length (pooled over decode-enabled runs)")
    ax.set_xticks(lengths)
    _savefig(fig, outfile_stem)
    print(f"[fig] wrote {outfile_stem}.pdf/.png")


def plot_box_compression_ratio_by_bucket(runs: list[Run], outfile_stem: str) -> None:
    """
    Boxplot of per-sentence compression_ratio within each bucket run.
    """
    data = []
    labels = []
    for r in runs:
        d = _load_summary(r.path)
        ratios = [float(x["compression_ratio"]) for x in d.get("individual_results", [])]
        if not ratios:
            continue
        data.append(ratios)
        labels.append(r.label)

    fig, ax = plt.subplots(figsize=(8.0, 4.4), constrained_layout=True)
    bp = ax.boxplot(
        data,
        tick_labels=labels,
        showfliers=True,
        patch_artist=True,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#dddddd")
        patch.set_edgecolor("#333333")
    for whisker in bp["whiskers"]:
        whisker.set(color="#333333", linewidth=0.8)
    for cap in bp["caps"]:
        cap.set(color="#333333", linewidth=0.8)
    ax.set_ylabel(r"Per-sentence compression rate $R_i=|b_i|/|x_i|$")
    ax.set_xlabel("Token-length bucket (GPT-2 tokenizer)")
    ax.set_title("Distribution of per-sentence compression rates by bucket")
    _savefig(fig, outfile_stem)
    print(f"[fig] wrote {outfile_stem}.pdf/.png")


def main() -> None:
    _set_academic_style()

    exp = ROOT / "experiments" / "01_baseline"
    print(f"[fig] ROOT={ROOT}")
    print(f"[fig] OUT_DIR={OUT_DIR}")

    # Version A: buckets aligned with *single-run* filtering used in the project.
    # These JSON files each contain N=100 sentences within the bucket’s token range.
    # 9–18 token buckets use 20260514 runs: hybrid decoder block-format fix + decode_test 100/100.
    runs_a = [
        Run(
            "8–10",
            exp / "compression_test_results_20260414_154239.json",
            note="min/max token length in file is 8–10; N=100 (compression-only run)",
        ),
        Run(
            "9–12",
            exp / "compression_test_results_20260514_130444.json",
            note="decode_test_enabled=true; N=100; lengths 9–12",
        ),
        Run(
            "13–14",
            exp / "compression_test_results_20260514_130620.json",
            note="decode_test_enabled=true; N=100; lengths 13–14",
        ),
        Run(
            "15–16",
            exp / "compression_test_results_20260514_130807.json",
            note="decode_test_enabled=true; N=100; lengths 15–16",
        ),
        Run(
            "16–18",
            exp / "compression_test_results_20260514_130219.json",
            note="decode_test_enabled=true; N=100; lengths 16–18",
        ),
    ]

    plot_grouped_bars(
        runs_a,
        title="Total UTF-8 vs compressed payload sizes by token-length bucket (N=100 per bucket)",
        outfile_stem="fig_total_bytes_by_token_bucket_runs",
    )

    # Version B: replicate the user’s earlier x-axis categories using available runs.
    # NOTE: This is a *visual companion* to the earlier exploratory chart; buckets are
    # defined by the closest matching experimental runs (see caption file).
    runs_b = [
        Run("8–10", exp / "compression_test_results_20260414_154239.json"),
        Run("9–12", exp / "compression_test_results_20260514_130444.json"),
        Run("13–14", exp / "compression_test_results_20260514_130620.json"),
        Run("16–18", exp / "compression_test_results_20260514_130219.json"),
    ]

    plot_grouped_bars(
        runs_b,
        title="Total UTF-8 vs compressed payload sizes (selected buckets; see caption)",
        outfile_stem="fig_total_bytes_selected_buckets_four_bars",
    )

    # --- Additional academic figures: reliability + distributions ---
    decode_runs = [
        Run("9–12", exp / "compression_test_results_20260514_130444.json"),
        Run("13–14", exp / "compression_test_results_20260514_130620.json"),
        Run("15–16", exp / "compression_test_results_20260514_130807.json"),
        Run("16–18", exp / "compression_test_results_20260514_130219.json"),
    ]
    plot_decode_success_bars(decode_runs, "fig_decode_success_rate_by_bucket")

    pool_paths = [r.path for r in decode_runs]
    plot_mean_compression_ratio_vs_token_length(
        pool_paths,
        "fig_mean_compression_ratio_vs_token_length_pooled",
        min_len=9,
        max_len=18,
    )

    box_runs = [
        Run("8–10", exp / "compression_test_results_20260414_154239.json"),
        Run("9–12", exp / "compression_test_results_20260514_130444.json"),
        Run("13–14", exp / "compression_test_results_20260514_130620.json"),
        Run("15–16", exp / "compression_test_results_20260514_130807.json"),
        Run("16–18", exp / "compression_test_results_20260514_130219.json"),
    ]
    plot_box_compression_ratio_by_bucket(box_runs, "fig_box_per_sentence_compression_ratio_by_bucket")

    print("[fig] Done. Outputs:")
    for stem in (
        "fig_total_bytes_by_token_bucket_runs",
        "fig_total_bytes_selected_buckets_four_bars",
        "fig_decode_success_rate_by_bucket",
        "fig_mean_compression_ratio_vs_token_length_pooled",
        "fig_box_per_sentence_compression_ratio_by_bucket",
    ):
        p_pdf = (OUT_DIR / stem).with_suffix(".pdf")
        p_png = (OUT_DIR / stem).with_suffix(".png")
        print(f"  - {p_pdf} exists={p_pdf.exists()}")
        print(f"  - {p_png} exists={p_png.exists()}")


if __name__ == "__main__":
    main()
