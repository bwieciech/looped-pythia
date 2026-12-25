from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import pandas as pd

from looped_pythia.experiment import load_results
from looped_pythia.plots import plot_gate_strip, plot_validation


def probe_table(results: dict) -> pd.DataFrame:
    table = pd.DataFrame(results["probe"])
    table["seed"] = table.seed.astype("Int64")
    return table[["cell", "seed", "log_is", "log_are", "ratio", "single_token"]]


def comparison_table(results: dict) -> pd.DataFrame:
    raw = pd.DataFrame(results["matrix"])
    grouped = raw.groupby("cell")
    columns = ["loss", "perplexity", "repeat_rate", "depth", "tokens_per_second"]
    table = grouped[columns].mean()
    for field in columns[:3]:
        table[f"{field}_sd"] = grouped[field].std()
    table["execution"] = grouped.execution.first()
    table["peak_bytes"] = grouped.peak_bytes.max()
    table["training_seconds"] = grouped.train_policy.first().map(
        results["manifest"]["training_seconds"]
    )
    for baseline in ("A", "D"):
        table[f"ppl_vs_{baseline}_percent"] = 100 * (
            table.perplexity / table.at[baseline, "perplexity"] - 1
        )
    return table


def comparison_text(results: dict) -> str:
    table = comparison_table(results)
    manifest = results["manifest"]
    settings = manifest["settings"]
    learned, random = table.loc["E"], table.loc["H"]
    gap = 100 * (learned.repeat_rate - random.repeat_rate)
    status = "Budget-mismatched" if abs(gap) > 2 else "Within two percentage points"
    title = f'# {settings["config"]["mode"].title()} · {manifest["split"]} blocks'
    if settings["config"].get("gate_mode") == "unconstrained":
        title += " · Unconstrained gate (no penalty, fixed threshold 0.5)"
    lines = [
        title,
        "",
        f"E minus H loss is {learned.loss-random.loss:+.5f} nats per target. "
        f"The repeat-rate gap against the H mean is {gap:+.2f} percentage points. **{status}.**",
        f'H sampled at the validation rate of {manifest["random_rate"]:.2%}. '
        f"Across the three masks, sample standard deviations were {random.loss_sd:.5f} nats, "
        f"{random.perplexity_sd:.3f} perplexity and {100*random.repeat_rate_sd:.2f} percentage points. "
        "These measure mask variation for one training seed.",
        "",
        "| Cell | Loss | Perplexity | Repeat | Depth | Inputs/s | Execution | Peak MiB | Train s | vs A | vs D |",
        "|:---|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|",
    ]
    for cell, row in table.iterrows():
        peak = f"{row.peak_bytes/2**20:.1f}" if pd.notna(row.peak_bytes) else "n/a"
        lines.append(
            f"| {cell} | {row.loss:.4f} | {row.perplexity:.3f} | {row.repeat_rate:.2%} | "
            f"{row.depth:.2f} | {row.tokens_per_second:.1f} | {row.execution} | {peak} | "
            f"{row.training_seconds:.2f} | {row.ppl_vs_A_percent:+.2f}% | {row.ppl_vs_D_percent:+.2f}% |"
        )
    gate = next(row for row in results["matrix"] if row["cell"] == "E")
    lines.extend(
        [
            "",
            "A/B share ordinary weights, C/D fixed-loop weights and E–H gated weights. "
            "Training seconds apply once per checkpoint. The last columns compare perplexity.",
            f'On {settings["device"]}, E throughput changed by '
            f'{learned.tokens_per_second/table.at["A","tokens_per_second"]-1:+.1%} against A and '
            f'{learned.tokens_per_second/table.at["D","tokens_per_second"]-1:+.1%} against D. '
            "Depth counts selected layers. Throughput includes routing and dispatch.",
            "",
            f'Gate threshold {gate["threshold"]:.6f}, ties {gate["ties"]}, score SD {gate["score_std"]:.5f}, '
            f'score collapse flag {gate["collapsed"]}, saturation {gate["saturation_fraction"]:.2%}, '
            f'repeat rate at 0.5 of {gate["uncalibrated_rate"]:.2%}.',
        ]
    )
    if "inputs" in gate:
        repeats = round(gate["inputs"] * gate["repeat_rate"])
        lines.append(f'E repeated {repeats:,} of {gate["inputs"]:,} positions.')
    if learned.repeat_rate == 0:
        lines.append("The gate skipped every position, so E used the same depth as F.")
    elif learned.repeat_rate == 1:
        lines.append("The gate repeated every position, so E used the same depth as G.")
    if manifest["random_rate"] in (0, 1):
        lines.append(
            "H is deterministic at this rate. Its three seeds cannot test token selection."
        )
    lines.extend(["", "### Random draws", ""])
    for row in results["matrix"]:
        if row["cell"] == "H":
            difference = 100 * (learned.repeat_rate - row["repeat_rate"])
            flag = " **Budget-mismatched.**" if abs(difference) > 2 else ""
            lines.append(
                f'- Seed {row["seed"]} repeated {row["repeat_rate"]:.2%} of positions. '
                f"E minus this draw was {difference:+.2f} percentage points.{flag}"
            )
    lines.append("")
    if abs(gap) > 2:
        lines.append(
            "The repeat budgets differ too much to attribute this result to selection alone."
        )
    if manifest["split"] == "validation":
        lines.append(
            "Smoke uses eight validation blocks. It cannot establish a test-set benefit."
        )
    return "\n".join(lines) + "\n"


def export_report(run: Union[str, Path]) -> Path:
    path = Path(run)
    results = load_results(path)
    for name in ("validation", "matrix", "routes"):
        table = pd.json_normalize(results[name])
        if "seed" in table:
            table["seed"] = table.seed.astype("Int64")
        table.to_csv(path / f"{name}.csv", index=False)
    probe_table(results).to_csv(path / "probe.csv", index=False)
    comparison_table(results).to_csv(path / "summary.csv")
    (path / "comparison.md").write_text(comparison_text(results))
    for plot, name in [
        (plot_validation, "validation-curves"),
        (plot_gate_strip, "gate-strip"),
    ]:
        figure = plot(results)
        figure.savefig(path / f"{name}.svg", metadata={"Date": None})
        plt.close(figure)
    return path
