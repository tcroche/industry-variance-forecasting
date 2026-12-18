"""Rebuild two 1920 x 1080 video figures from the two published loss tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parents[1] / "report"
INK, MUTED, GRID = "#172F3F", "#465F6E", "#D8E2E6"
COLORS = {"persistence": "#96AAB3", "har": "#536B78", "lstm": "#006D77", "cnn": "#AD461B"}
LABELS = {"persistence": "Persistence", "har": "HAR", "lstm": "LSTM", "cnn": "CNN"}


def frame(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    fig.text(.05, .922, "HELD-OUT TEST    /    2016–2025", size=15, color=COLORS["lstm"], weight="bold")
    fig.text(.05, .822, title, size=32, weight="bold", color=INK)
    fig.text(.05, .756, subtitle, size=17, color=MUTED)
    for y in (.711, .205):
        fig.add_artist(plt.Line2D([.05, .95], [y, y], transform=fig.transFigure, color=GRID, lw=1.3))
    return fig


def panel(fig, left, title, names, values, ticks, fmt):
    fig.text(left, .644, title, size=20, weight="bold", color=INK)
    ax = fig.add_axes([left + .103, .278, .242, .33])
    ax.set_xlim(0, ticks[-1])
    ax.set_ylim(len(names) - .5, -.5)
    ax.set_axisbelow(True)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.tick_params(axis="x", labelsize=13, colors=MUTED, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.barh(range(len(names)), values, color=[COLORS[n] for n in names],
            height=.56 if len(names) == 4 else .43)
    for i, (name, value) in enumerate(zip(names, values)):
        color = COLORS[name] if name in ("lstm", "cnn") else INK
        trans = ax.get_yaxis_transform()
        ax.text(-.425, i, LABELS[name], transform=trans, va="center", color=color, size=15,
                weight="bold" if name in ("lstm", "cnn") else "normal")
        ax.text(1.356, i, format(value, fmt), transform=trans, ha="right", va="center",
                color=color, size=16, weight="bold")


def save(fig, filename):
    fig.savefig(REPORT / filename, dpi=120, facecolor="white")
    plt.close(fig)


def results(summary):
    fig = frame("Both networks recorded lower losses than HAR",
                "Five-session forecasts for 49 US industries over 502 dates. Lower values are better.")
    names = list(LABELS)
    for left, title, metric, step in [
        (.05, "Log variance MSE", "mse_log_rv", .35),
        (.519, "QLIKE", "qlike", .30),
    ]:
        losses = summary.loc[names, metric]
        panel(fig, left, title, names, losses, np.arange(5) * step, ".4f")
        reductions = 100 * (1 - losses / losses.har)
        fig.text(left, .131, "Reduction vs HAR", color=MUTED, size=15)
        for offset, model in [(.181, "lstm"), (.319, "cnn")]:
            fig.text(left + offset, .131, f"{LABELS[model]} {reductions[model]:.2f}%",
                     color=COLORS[model], size=15, weight="bold")
    fig.text(.05, .051, "Each network score averages losses over industries, three seeds and forecast dates.",
             color=MUTED, size=14)
    save(fig, "test_results.png")


def qlike(summary, blocks):
    delta = blocks.cnn_qlike - blocks.lstm_qlike
    names = ["cnn", "lstm"]
    wins = [-delta[delta < 0], delta[delta > 0]]
    counts = [len(w) for w in wins]
    sizes = [w.mean() for w in wins]
    assert sum(counts) == len(delta) and counts[0] > counts[1] and delta.mean() > 0
    np.testing.assert_allclose((counts[1] * sizes[1] - counts[0] * sizes[0]) / len(delta),
                               delta.mean(), atol=1e-12, rtol=0)
    fig = frame("Why the LSTM had the lower mean QLIKE",
                "A win means lower QLIKE on that date. The margin is the difference in loss on dates the model won.")
    panel(fig, .05, "Wins across 502 dates", names, counts, [0, 75, 150, 225, 300], "d")
    panel(fig, .519, "Mean margin on winning dates", names, sizes, [0, .02, .04, .06, .08], ".6f")
    fig.text(.05, .129, "Mean QLIKE", color=INK, size=19, weight="bold")
    for left, model in [(.238, "cnn"), (.449, "lstm")]:
        fig.text(left, .129, f"{LABELS[model]}  {summary.loc[model, 'qlike']:.6f}",
                 color=COLORS[model], size=19, weight="bold")
    fig.text(.95, .129, f"CNN − LSTM  {delta.mean():+.6f}", ha="right", color=INK, size=18)
    fig.text(.05, .051, "The larger average margin on LSTM wins outweighed the two extra CNN wins.",
             size=15, color=MUTED)
    save(fig, "test_qlike.png")


def main():
    summary = pd.read_csv(REPORT / "test_summary.csv", index_col="model")
    blocks = pd.read_csv(REPORT / "test_blocks.csv", index_col="forecast_date", parse_dates=[0])
    assert len(blocks) == 502 and blocks.index.is_unique and blocks.index.is_monotonic_increasing
    assert blocks.index.year.min() == 2016 and blocks.index.year.max() == 2025
    assert summary.index.is_unique and set(summary.index) == set(LABELS)
    assert np.isfinite(blocks.to_numpy()).all() and (blocks.to_numpy() >= 0).all()
    for metric in ("mse_log_rv", "qlike"):
        for model in LABELS:
            np.testing.assert_allclose(blocks[f"{model}_{metric}"].mean(), summary.loc[model, metric],
                                       rtol=0, atol=1e-12)
        assert summary.loc["har", metric] > max(summary.loc[["lstm", "cnn"], metric])
    results(summary)
    qlike(summary, blocks)


if __name__ == "__main__":
    main()
