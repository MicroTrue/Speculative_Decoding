"""Render the six measured B2-C diagnostic figures."""

import numpy as np


def render(output, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "b2c", "font.size": 10})
    datasets = results["dataset"]
    display = {"pg19": "PG-19", "retrieval": "Retrieval", "ultrachat": "UltraChat"}

    def save(fig, name):
        for ax in fig.axes:
            ax.grid(axis="y", alpha=0.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)

    def means_and_errors(metrics, key, multiplier):
        point = np.array([metric[key] if metric and metric[key] is not None else np.nan
                          for metric in metrics]) * multiplier
        bounds = np.array([metric[f"{key}_ci95"] or [np.nan, np.nan] if metric else [np.nan, np.nan]
                           for metric in metrics]) * multiplier
        errors = np.maximum(0, np.stack([point - bounds[:, 0], bounds[:, 1] - point]))
        return point, errors

    for key, label, filename, multiplier in (
        ("disagreement", "Draft top-1 disagreement (%)", "quintile-disagreement", 100),
        ("kl", "Teacher-to-draft KL (nats)", "quintile-draft-kl", 1),
        ("tv", "Teacher-to-draft total variation", "quintile-tv", 1),
    ):
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, (name, stats) in enumerate(datasets.items()):
            values = [slot["metrics"][key] for slot in stats["quintiles"].values()]
            points, errors = means_and_errors(values, "token", multiplier)
            x = np.arange(5) + (i - 1) * 0.08
            ax.plot(x, points, "o-", label=display[name])
            ax.errorbar(x, points, yerr=errors, fmt="none", color=ax.lines[-1].get_color(), capsize=3)
        ax.set(xlabel="Within-dataset sensitivity quintile (ties kept together)", ylabel=label,
               xticks=range(5), xticklabels=[f"Q{i}" for i in range(1, 6)])
        save(fig, filename)

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, stats) in enumerate(datasets.items()):
        table = stats["high_sensitivity"]
        values = [entry["enrichment"] for key, entry in table.items() if key.startswith("top_")]
        points, errors = means_and_errors(values, "token", 1)
        x = np.arange(5) + (i - 1) * 0.08
        ax.errorbar(x, points, yerr=errors, marker="o", capsize=3, label=display[name])
        if name == "pg19":
            value, error = means_and_errors([table["kl_0.1"]["enrichment"]], "token", 1)
            ax.errorbar([5], value, yerr=error, marker="D", capsize=3, label="PG-19 fixed threshold")
    ax.axhline(1, color="0.45", linestyle="--")
    ax.set(xlabel="Sensitivity subset (cutoff ties included)", ylabel="Disagreement relative to full dataset",
           xticks=range(6), xticklabels=["Top 50%", "Top 25%", "Top 20%", "Top 10%", "Top 5%", "≥0.1 nats"])
    save(fig, "high-sensitivity-enrichment")

    fig, axes = plt.subplots(len(datasets), 2, figsize=(10, 3.8 * len(datasets)), squeeze=False)
    for (left, right), (name, stats) in zip(axes, datasets.items()):
        diagnostic = stats["nonlinear"]
        left.plot([0, 1], [0, 1], "--", color="0.5", label="Chance")
        prevalence = diagnostic["prevalence"]
        right.axhline(prevalence, linestyle="--", color="0.5", label=f"Prevalence {prevalence:.3f}")
        for predictor, outcome in diagnostic["predictors"].items():
            curve = outcome["curves"]
            if curve is None:
                continue
            label = predictor.capitalize()
            auc = outcome["metrics"]["auroc"]
            ap = outcome["metrics"]["average_precision"]
            left.plot(curve["fpr"], curve["recall"], label=format_interval(label, auc))
            right.step(curve["recall"], curve["precision"], where="pre", label=format_interval(label, ap))
        left.set(title=f"{display[name]} · ROC", xlabel="False positive rate", ylabel="Recall",
                 xlim=(0, 1), ylim=(0, 1.01))
        right.set(title=f"{display[name]} · precision–recall", xlabel="Recall", ylabel="Precision",
                  xlim=(0, 1), ylim=(0, 1.01))
    save(fig, "disagreement-predictors")

    candidates = results["weighting"]["candidates"]
    labels = [name.replace("_", " ") for name in candidates]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    total_base, extra_base = np.zeros(len(candidates)), np.zeros(len(candidates))
    for name in datasets:
        amounts = [item["dataset_mass"][name] for item in candidates.values()]
        total = np.array([item["total_share"] for item in amounts]) * 100
        extra = np.array([item["extra_share"] or 0 for item in amounts]) * 100
        left.bar(labels, total, bottom=total_base, label=display[name])
        right.bar(labels, extra, bottom=extra_base, label=display[name])
        total_base += total
        extra_base += extra
    left.set_ylabel("Share of total weight (%)")
    right.set_title("Share of added weight (%)")
    for i, item in enumerate(candidates.values()):
        left.text(i, 102, f"ESS {item['relative_ess']:.0%}", ha="center", va="bottom", fontsize=8)
    for ax in (left, right):
        ax.set_ylim(0, 114)
        ax.tick_params(axis="x", labelrotation=20)
    save(fig, "candidate-weight-mass")


def format_interval(label, metric):
    value, ci = metric["value"], metric["ci95"]
    if ci:
        return f"{label} {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{label} {value:.3f}"
