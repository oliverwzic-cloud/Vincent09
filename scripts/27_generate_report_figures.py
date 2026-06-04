import json
import glob
from pathlib import Path
import os
import matplotlib.pyplot as plt


def find_latest_results(pattern: str):
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return files[0] if files else None


def load_results(file_path: str):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def plot_curves(results_json: dict, out_dir: Path):
    # Support multiple possible schemas
    items = (
        results_json.get('individual_results')
        or results_json.get('detailed')
        or results_json.get('results')
        or []
    )
    if isinstance(items, dict) and 'tests' in items:
        items = items['tests']

    ratios = []
    originals = []
    compressed = []
    labels = []

    for i, it in enumerate(items):
        r = it.get('compression_ratio')
        if r is None and 'compressed_size_bytes' in it and 'original_size_bytes' in it:
            denom = it['original_size_bytes'] or 1
            r = it['compressed_size_bytes'] / denom
        if r is None:
            continue
        ratios.append(r)
        originals.append(it.get('original_size_bytes', 0))
        compressed.append(it.get('compressed_size_bytes', 0))
        labels.append(str(i + 1))

    if not ratios:
        return []

    outputs = []

    # Curve: compression ratio per sentence and cumulative average
    plt.figure(figsize=(9, 4.5))
    plt.plot(range(1, len(ratios) + 1), ratios, label='per-sentence ratio', marker='o', linewidth=1)
    cum_avg = []
    s = 0.0
    for i, v in enumerate(ratios, 1):
        s += v
        cum_avg.append(s / i)
    plt.plot(range(1, len(ratios) + 1), cum_avg, label='cumulative avg', linestyle='--')
    plt.xlabel('Sentence Index')
    plt.ylabel('Compression Ratio (lower is better)')
    plt.title('Compression Ratio Curve')
    plt.grid(True, alpha=0.3)
    plt.legend()
    curve_path = out_dir / 'compression_ratio_curve.png'
    plt.tight_layout()
    plt.savefig(curve_path, dpi=150)
    plt.close()
    outputs.append(curve_path)

    # Bars: original vs compressed sizes
    plt.figure(figsize=(10, 4.5))
    x = range(1, len(originals) + 1)
    plt.bar(x, originals, label='Original (bytes)', alpha=0.7)
    plt.bar(x, compressed, label='Compressed (bytes)', alpha=0.7)
    plt.xlabel('Sentence Index')
    plt.ylabel('Bytes')
    plt.title('Original vs Compressed Sizes')
    plt.legend()
    plt.tight_layout()
    bars_path = out_dir / 'size_bars.png'
    plt.savefig(bars_path, dpi=150)
    plt.close()
    outputs.append(bars_path)

    return outputs


def main():
    root = Path(__file__).resolve().parents[1]
    exp_dir = root / 'experiments' / '01_baseline'
    out_dir = root / 'docs' / 'images'
    ensure_dir(out_dir)

    latest = find_latest_results(str(exp_dir / 'compression_test_results_*.json'))
    if not latest:
        print('No results JSON found.')
        return

    print(f'Using results: {latest}')
    results = load_results(latest)

    outputs = plot_curves(results, out_dir)
    for p in outputs:
        print(f'Generated: {p}')


if __name__ == '__main__':
    main()


