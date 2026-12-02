"""Deterministic, publication-sized plots from aggregated records."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from .stats import BASE

MODELS = {
    "logistic": ("Logistic regression", "#195F81", "o"),
    "boosting": ("Gradient boosting", "#AA461B", "s"),
    "mlp": ("PyTorch MLP", "#36714F", "^"),
}
FAMILIES = (
    ("Training sample size", [250, 1000, 4000], ["250", "1,000", "4,000"]),
    ("Training label noise", [0.0, 0.1, 0.2, 0.3], ["0%", "10%", "20%", "30%"]),
    ("Test feature mean shift", [0.0, 1.0, 2.0], ["0", "+1", "+2"]),
)


def points(rows, family):
    if family == 0:
        return {r["n"]: r for r in rows if r["noise"] == 0 and r["shift"] == 0}
    if family == 1:
        return {r["noise"]: r for r in rows if r["n"] == 4000 and r["shift"] == 0}
    return {r["shift"]: r for r in rows if r["condition"] == BASE}


def plot_performance(cells, path):
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(4, 3, figsize=(10.5, 9.0), sharex="col", sharey="row")
        for row_index, (generator, metric) in enumerate(
            (
                ("linear", "auroc"),
                ("linear", "brier"),
                ("nonlinear", "auroc"),
                ("nonlinear", "brier"),
            )
        ):
            for col_index, (family, levels, labels) in enumerate(FAMILIES):
                ax = axes[row_index, col_index]
                if row_index == 0:
                    ax.set_title(family, loc="left", fontweight="bold")
                for model, (label, color, marker) in MODELS.items():
                    rows = [r for r in cells if r["generator"] == generator and r["model"] == model]
                    domain = points(rows, col_index)
                    values = [domain.get(level, {}).get(metric) for level in levels]
                    ax.plot(range(len(levels)), values, color=color, marker=marker, label=label)
                ax.set_xticks(range(len(levels)), labels)
                ax.set_ylim((0.45, 0.95) if metric == "auroc" else (0.10, 0.35))
                # Expand the reference range if observed values fall outside it.
                values = [
                    r[metric]
                    for r in cells
                    if r["generator"] == generator and r[metric] is not None
                ]
                if values:
                    low, high = ax.get_ylim()
                    ax.set_ylim(min(low, min(values) - 0.01), max(high, max(values) + 0.01))
                ax.grid(axis="y", alpha=0.25)
                if col_index == 0:
                    ax.set_ylabel(
                        f"{generator.capitalize()} · {metric.upper() if metric == 'auroc' else 'Brier'}"
                    )
        legends, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(legends, labels, loc="lower center", ncols=3, frameon=False)
        fig.suptitle(
            "Classifier performance across paired synthetic worlds",
            x=0.08,
            ha="left",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0.02, 0.05, 0.99, 0.96))
        fig.savefig(path, dpi=145)
        plt.close(fig)


def plot_tails(cells, path):
    strata = (
        ("all_error", "All test rows", "#195F81", "o"),
        ("lower_error", "Below source p10", "#905485", "v"),
        ("upper_error", "Above source p90", "#AA461B", "^"),
    )
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True, sharey=True)
        for row, generator in enumerate(("linear", "nonlinear")):
            for column, (model, (title, _, _)) in enumerate(MODELS.items()):
                ax = axes[row, column]
                if row == 0:
                    ax.set_title(title, loc="left", fontweight="bold")
                shifted = points(
                    [r for r in cells if r["generator"] == generator and r["model"] == model], 2
                )
                for metric, label, color, marker in strata:
                    values = [shifted.get(shift, {}).get(metric) for shift in (0.0, 1.0, 2.0)]
                    ax.plot([0, 1, 2], values, label=label, color=color, marker=marker)
                ax.set_xticks([0, 1, 2], ["0", "+1", "+2"])
                ax.set_ylim(0, 1)
                ax.grid(axis="y", alpha=0.25)
                if column == 0:
                    ax.set_ylabel(f"{generator.capitalize()} · error")
                if row == 1:
                    ax.set_xlabel("Test feature mean shift")
        legends, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(legends, labels, loc="lower center", ncols=3, frameon=False)
        fig.suptitle(
            "Misclassification inside each test domain and in the two tails",
            x=0.08,
            ha="left",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0.02, 0.08, 0.99, 0.94))
        fig.savefig(path, dpi=145)
        plt.close(fig)
