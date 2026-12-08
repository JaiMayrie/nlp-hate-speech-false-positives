"""Render the paper's measured HateCheck rates from the completed result CSV."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    order = ["released", "full_unweighted", "frozen_encoder", "full_weighted"]
    frame = pd.read_csv(args.results_root / "results/final_hatecheck_comparison.csv").set_index("condition").loc[order]
    labels = ["Released", "Control", "Frozen", "Weighted"]
    colors = ["#727985", "#2563eb", "#0891a8", "#7c3aed"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), sharey=True)
    for ax, metric, title in zip(axes, ["fpr", "fnr"], ["False-positive rate", "False-negative rate"]):
        values = frame[metric].to_numpy() * 100
        ax.bar(range(4), values, color=colors, width=0.76)
        ax.set_title(title)
        ax.set_xticks(range(4), labels)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.text(i, value + 2, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)
    axes[0].set_ylabel("Percent")
    fig.tight_layout(w_pad=1.2, pad=0.4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ["pdf", "png"]:
        fig.savefig(args.output_dir / f"hatecheck_tradeoff.{extension}", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    main()
