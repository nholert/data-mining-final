"""Metrics and figures for the final presentation; no test-set tuning."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from PIL import Image
import torch
from models import image_tensor
from data_loader import fetch

COLORS = ["#849399", "#227D89", "#E69F00", "#785C9D", "#39743D"]
NAMES = {"hostile_present": "Hostile mob", "drop_off": "Fall hazard", "lava": "Lava", "dark_cave": "Dark cave",
         "sky_visible": "Visible sky", "open_surface": "Open surface"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#263943",
                     "text.color": "#263943", "xtick.color": "#263943", "ytick.color": "#263943",
                     "figure.facecolor": "white", "savefig.facecolor": "white", "axes.axisbelow": True})


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def evaluate(test, probabilities, hazards, conditions):
    metrics, groups, context = [], [], []
    y = test.danger.to_numpy()
    for name, p in probabilities.items():
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        metrics.append({"model": name, "n_test": len(y), "accuracy": accuracy_score(y, pred),
                        "balanced_accuracy": balanced_accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
                        "danger_recall": tp / (tp + fn), "safe_specificity": tn / (tn + fp),
                        "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp})
        for hazard in hazards:
            mask = test["label_" + hazard].to_numpy() == 1
            groups.append({"model": name, "hazard": hazard, "n": int(mask.sum()),
                           "recall": pred[mask].mean() if mask.any() else np.nan})
        # Only among target-negative images: how often is context mistaken for danger?
        for condition in conditions:
            if "label_" + condition not in test:
                continue
            for state in (0, 1):
                mask = (y == 0) & (test["label_" + condition].to_numpy() == state)
                context.append({"model": name, "condition": condition, "present": state, "n": int(mask.sum()),
                                "false_positive_rate": pred[mask].mean() if mask.any() else np.nan})
    return pd.DataFrame(metrics), pd.DataFrame(groups), pd.DataFrame(context)


def performance_figure(metrics, groups, path):
    names = metrics.model.tolist()
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.3), gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(names))
    width = 0.34
    a.bar(x - width / 2, metrics.accuracy, width, color="#227D89", label="Accuracy")
    a.bar(x + width / 2, metrics.balanced_accuracy, width, color="#9DBDBB", label="Balanced accuracy")
    a.set_xticks(x, names, rotation=28, ha="right")
    a.set_title("Overall classification")
    a.set_ylim(0, 1.05)
    a.set_ylabel("Fraction correct")
    a.legend(frameon=False, loc="upper left")

    hazards = groups.hazard.unique()
    x = np.arange(len(hazards))
    width = 0.75 / len(names)
    for k, name in enumerate(names):
        rows = groups[groups.model == name].set_index("hazard").reindex(hazards)
        b.bar(x + (k - (len(names) - 1) / 2) * width, rows.recall, width, color=COLORS[k], label=name)
    counts = groups.groupby("hazard").n.first()
    b.set_xticks(x, [f"{NAMES.get(h, h)}\n(n={counts[h]})" for h in hazards])
    b.set_ylim(0, 1.05)
    b.set_title("Recall among images containing each hazard")
    b.set_ylabel("Fraction detected as dangerous")
    b.legend(frameon=False, ncol=2, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.14))
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"How well does each model recognize visible danger?  |  Held-out test set (n={metrics.n_test.iloc[0]})",
                 fontsize=16, weight="bold", y=1.02)
    fig.text(0.5, -0.04, "Hazard groups can overlap. No bar is shown when a hazard has no positive test examples.",
             ha="center", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def embedding_figure(curve, path):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for method, color in [("PCA + LR", "#E69F00"), ("AE + LR", "#785C9D")]:
        rows = curve[curve.method == method].sort_values("dimension")
        ax.plot(rows.dimension, rows.validation_balanced_accuracy, marker="o", ms=7, lw=2.5,
                color=color, label=method)
    dims = sorted(curve.dimension.unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.axhline(0.5, color="#849399", linestyle="--", lw=1.2, label="Chance / constant classifier")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Embedding dimension (number of features)")
    ax.set_ylabel("Validation balanced accuracy")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("How much visual information is needed?", fontsize=17, weight="bold")
    ax.set_title("Same logistic classifier after linear or nonlinear image compression", fontsize=11, weight="normal")
    fig.tight_layout()
    save(fig, path)


def environment_figure(context, path):
    if context.empty:
        return
    conditions = context.condition.unique()
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.5 * len(conditions), 5.2), squeeze=False, sharey=True)
    for ax, condition in zip(axes.flat, conditions):
        data = context[context.condition == condition]
        names = data.model.unique()
        counts = data.groupby("present").n.first()
        for j, status in enumerate([0, 1]):
            rows = data[data.present == status].set_index("model").reindex(names)
            ax.bar(np.arange(len(names)) + (j - 0.5) * 0.34, rows.false_positive_rate,
                   width=0.34, color=["#A1ABB0", "#227D89"][j],
                   label=f"{'Present' if status else 'Absent'} (n={counts.get(status, 0)})")
        ax.set_xticks(np.arange(len(names)), names, rotation=38, ha="right")
        ax.set_title(NAMES.get(condition, condition))
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0, 0].set_ylabel("False-positive rate among hazard-negative images")
    fig.suptitle("Do environmental features trigger false alarms?", fontsize=16, weight="bold")
    fig.text(0.5, -0.035, "Present/absent are dataset labels; unknowns are excluded. Observational associations are not causal.",
             ha="center", fontsize=10)
    fig.tight_layout()
    save(fig, path)


@torch.no_grad()
def cam_figure(model, images, test, prob, revision, hazards, device, seed, path):
    y = test.danger.to_numpy()
    pred = (prob >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    categories = [(1, 1, "True positive"), (0, 0, "True negative"),
                  (0, 1, "False positive"), (1, 0, "False negative")]
    examples = []
    model.eval()
    for truth, prediction, name in categories:
        candidates = np.flatnonzero((y == truth) & (pred == prediction))
        idx = int(rng.choice(candidates)) if len(candidates) else None
        if idx is None:
            examples.append((name, len(candidates), None, None, None))
            continue
        tensor = image_tensor(images[idx:idx + 1]).to(device)
        heat = np.maximum(model.cam(tensor)[0].cpu().numpy(), 0)
        with Image.open(fetch(test.file_name.iloc[idx], revision)) as im:
            original = im.convert("RGB").resize((512, 288), Image.Resampling.BILINEAR)
            original = np.asarray(original)
        examples.append((name, len(candidates), idx, original, heat))
    vmax = max([float(e[4].max()) for e in examples if e[4] is not None] + [1e-8])
    fig, axes = plt.subplots(4, 2, figsize=(10, 11.8), gridspec_kw={"hspace": 0.24, "wspace": 0.07})
    axes[0, 0].set_title("Screenshot", fontsize=13)
    axes[0, 1].set_title("Positive evidence for danger", fontsize=13)
    for r, (name, count, idx, original, heat) in enumerate(examples):
        for ax in axes[r]:
            ax.set_axis_off()
        if idx is None:
            axes[r, 0].text(0.5, 0.5, f"{name}: no test examples", ha="center", va="center")
            continue
        axes[r, 0].imshow(original)
        axes[r, 1].imshow(original)
        axes[r, 1].imshow(heat, cmap="magma", vmin=0, vmax=vmax, alpha=np.clip(heat / vmax, 0, 1) * 0.8,
                          interpolation="bilinear", extent=(-0.5, 511.5, 287.5, -0.5))
        labels = [NAMES.get(h, h) for h in hazards if test["label_" + h].iloc[idx] == 1]
        label_text = ", ".join(labels) if labels else "No selected hazard"
        axes[r, 0].text(0, -0.035, f"{name} (1 of {count}) | {label_text}", transform=axes[r, 0].transAxes,
                        va="top", fontsize=10, weight="bold")
        axes[r, 1].text(0, -0.035, f"Predicted danger probability: {prob[idx]:.2f}", transform=axes[r, 1].transAxes,
                        va="top", fontsize=10)
    fig.suptitle("Where does the CNN see danger?", fontsize=18, weight="bold", y=0.97)
    fig.text(0.5, 0.035, f"One random example per outcome (seed {seed}); warm regions increase the danger logit. Shared color scale.",
             ha="center", fontsize=9)
    save(fig, path)
