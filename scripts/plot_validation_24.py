"""Plot the cap-24 validation ablations from the shared tables, without PyTorch."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.data import ROOT


ROWS = [
    ("squared", 66, "Squares only   66"),
    ("signed", 22, "Signed   22"),
    ("signed", 66, "Signed   66"),
    ("signed", 132, "Signed   132"),
    ("market_masked", 66, "Market masked   66"),
    ("market", 66, "Market included   66"),
]


def main():
    report = ROOT / "report"
    runs = pd.read_csv(report / "validation_budget.csv").set_index(
        ["model", "inputs", "lookback", "seed"], verify_integrity=True
    ).sort_index()
    har = pd.read_csv(report / "validation_baselines.csv", index_col="model").loc["har"]
    if len(runs) != 36:
        raise ValueError("Expected 36 unique configurations and seeds combined.")
    colors = {"lstm": "#006D77", "cnn": "#AD461B"}
    markers = {"lstm": "o", "cnn": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True)
    fig.subplots_adjust(left=.215, right=.985, top=.78, bottom=.105, wspace=.105)
    for ax, metric, title in zip(axes, ["mse_log_rv", "qlike"], ["Log RV MSE", "QLIKE"]):
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold", pad=6)
        ax.axvline(har[metric], color="#343F50", ls="--", lw=1)
        for pos, (mode, window, label) in enumerate(ROWS):
            if pos % 2 == 0:
                ax.axhspan(pos - .5, pos + .5, color="#F1F4F6", zorder=-2)
            for name, shift in [("lstm", -.15), ("cnn", .15)]:
                values = runs.loc[(name, mode, window), metric + "_24"]
                if values.index.tolist() != [0, 1, 2] or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete input for {name} {label}.")
                y = pos + shift
                color = colors[name]
                ax.hlines(y, values.min(), values.max(), color=color, lw=.9)
                ax.scatter(values, [y] * 3, marker=markers[name], s=13, linewidth=.85,
                           facecolor="white", edgecolor=color, zorder=3)
                ax.scatter(values.mean(), y, marker=markers[name], s=22, color=color, zorder=4)
        ax.set_yticks(range(len(ROWS)), [row[2] for row in ROWS])
        ax.set_ylim(len(ROWS) - .5, -.5)
        ax.set_xticks([.65, .68, .71, .74, .77, .80] if metric == "mse_log_rv"
                      else [.36, .38, .40, .42, .44, .46])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8, pad=4)
        ax.grid(axis="x", color="#DAE1E5", lw=.45)
        ax.set_axisbelow(True)
    fig.text(.017, .932, "Validation 2006–2015", fontsize=9.5, fontweight="bold")
    fig.text(.017, .866, "24-epoch cap  /  Lower is better", fontsize=8)
    handles = [Line2D([], [], marker=markers[n], color=c, lw=1, ms=4.5, label=n.upper())
               for n, c in colors.items()]
    handles.append(Line2D([], [], color="#343F50", ls="--", lw=1, label="HAR"))
    fig.legend(handles=handles, ncol=3, loc="upper right", frameon=False, fontsize=8)
    fig.text(.978, .866, "Open markers show seeds. Filled markers show means.",
             fontsize=7.6, ha="right")
    fig.savefig(report / "validation_ablations_24.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
