from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

COLORS = {"ordinary": "#36508e", "fixed": "#b2542c", "gated": "#00766b"}


def plot_validation(results: dict) -> Figure:
    records = pd.DataFrame(results["validation"])
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, field, label in zip(
        axes, ("tokens", "seconds"), ("Training input tokens", "Training time (s)")
    ):
        for policy, group in records.groupby("train_policy", sort=False):
            axis.plot(
                group[field],
                group.loss,
                color=COLORS[policy],
                label=policy,
                marker="o",
                markersize=4,
            )
        axis.set_xlabel(label)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation loss (nats / target)")
    axes[0].legend(frameon=False)
    axes[1].set_xlim(0, records.groupby("train_policy").seconds.max().min())
    plt.close(figure)
    return figure


def plot_gate_strip(results: dict) -> Figure:
    routes = results["routes"]
    figure, axis = plt.subplots(
        figsize=(max(7, len(routes) * 1.6), 2), layout="constrained"
    )
    axis.set(xlim=(0, len(routes)), ylim=(0, 1.1))
    axis.axis("off")
    for item in routes:
        position = item["position"]
        color = COLORS["gated"] if item["repeat"] else "#475569"
        axis.add_patch(
            FancyBboxPatch(
                (position + 0.04, 0.07),
                0.92,
                0.8,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor=color,
                edgecolor="none",
            )
        )
        for height, value, size in (
            (0.7, item["text"].replace(" ", "·"), 12),
            (0.45, f'{item["score"]:.4f}', 11),
            (0.23, "repeat" if item["repeat"] else "skip", 10),
        ):
            axis.text(
                position + 0.5,
                height,
                value,
                color="white",
                ha="center",
                va="center",
                fontsize=size,
            )
    axis.text(
        0,
        1,
        f'Repeat at or above {routes[0]["threshold"]:.4f}    ·    Middle dots mark spaces',
        fontsize=11,
        va="center",
    )
    plt.close(figure)
    return figure


def save_article_figure(figure: Figure, path: Path) -> None:
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "looped-pythia"}):
        figure.savefig(path, metadata={"Date": None})


def loss_bars(axis: Axes, values: pd.Series, labels: List[str]) -> None:
    bars = axis.barh(labels, values.fillna(0), height=0.62)
    annotations = [
        "n/a" if pd.isna(value) else f"{value:+.3f}".replace("-", "−")
        for value in values
    ]
    axis.bar_label(bars, labels=annotations, padding=3)
    axis.invert_yaxis()
    axis.set_xlabel("Loss difference (nats per target)")


def plot_routing_diagnostic(diagnostic: dict) -> Figure:
    groups = pd.DataFrame(diagnostic["groups"]).set_index("group")
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    loss_bars(
        left,
        groups.loc[["Skip", "Repeat", "All"], "change_E_H"],
        ["E skips", "E repeats", "All positions"],
    )
    loss_bars(
        right,
        groups.loc[[f"Score Q{i}" for i in range(1, 6)], "change_G_F"],
        ["Lowest 20%", "Q2", "Q3", "Q4", "Highest 20%"],
    )
    left.set_title("Learned minus random loss")
    right.set_title("Two passes minus one pass")
    left.axvline(0, color="black", linewidth=0.8)
    for axis, lower, upper in [(left, -0.18, 0.12), (right, 0, 0.30)]:
        start, stop = axis.dataLim.intervalx
        margin = max(0.06, (stop - start) * 0.25)
        axis.set_xlim(
            min(lower, start - margin) if start < 0 else lower,
            max(upper, stop + margin),
        )
        axis.locator_params(axis="x", nbins=3)
    figure.tight_layout(pad=1.1, w_pad=1.7)
    plt.close(figure)
    return figure


def plot_repeat_rates(experiments: Dict[str, dict]) -> Figure:
    steps_count = len(experiments["budgeted"]["training_rates"])
    if (
        not steps_count
        or len(experiments["unconstrained"]["training_rates"]) != steps_count
    ):
        raise ValueError("Compare two complete training histories of the same length")
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    for name, style, label in [
        ("budgeted", "--", "With penalty"),
        ("unconstrained", "-", "No penalty"),
    ]:
        results = experiments[name]
        rates = pd.Series(results["training_rates"])
        windows = rates.groupby(rates.index // 10).mean()
        steps = [min(start + 10, len(rates)) for start in range(0, len(rates), 10)]
        left.plot(steps, windows, style, label=label)
        records = pd.DataFrame(results["validation"])
        gated = records[records.train_policy == "gated"]
        right.plot(
            gated.step,
            gated.uncalibrated_rate,
            style,
            marker="o",
            markersize=4.5,
            label=label,
        )
    left.set_title("Sampled repeats during training")
    right.set_title("Validation repeats at a 0.5 cutoff")
    left.set_ylim(0, max(0.56, left.dataLim.ymax + 0.03))
    right.set_ylim(-0.04, max(0.84, right.dataLim.ymax + 0.04))
    right.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    for axis in (left, right):
        axis.set_xlim(-12, steps_count + 12)
        axis.set_xticks(gated.step)
        axis.set_xlabel("Training update")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(loc="center right")
    right.legend(loc="upper right")
    figure.tight_layout(pad=1.1, w_pad=1.7)
    plt.close(figure)
    return figure
