from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import torch
import pandas as pd
import ast
import numpy as np
import argparse
from typing import Tuple
import transformers
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.metrics import brier_score_loss

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import re



class TQDMProgressBar:
    """
    Just a small utility class to be able to add a progress bar when conducting hyperparameter search using Optuna
    """

    def __init__(self, n_trials, desc):
        self.pbar = tqdm(total=n_trials, desc=desc)

    def __call__(self, study, trial):
        self.pbar.update(1)

    def close(self):
        self.pbar.close()



def binary_metrics_hf(pred: transformers.EvalPrediction) -> dict[str, float]:
    """
    Adapter for Hugging Face `Trainer.compute_metrics` in **binary classification**.

    Parameters
    ----------
    pred : transformers.EvalPrediction
        Container with:
        - `predictions` : np.ndarray
            Model outputs for the eval set. 
        - `label_ids` : np.ndarray
            Ground-truth labels (shape (n,) or (n, 1)).

    Returns
    -------
    dict[str, float]
        Metrics produced by `binary_metrics`,
    """
    proba_pred = torch.softmax(torch.tensor(pred.predictions), dim=1).numpy()[:, 1]

    return binary_metrics(predictions=np.argmax(pred.predictions, axis=-1), proba_predictions=proba_pred, label=pred.label_ids)


def binary_metrics(predictions, proba_predictions, label, dataset: str | None = None, risk_bins: Tuple[float, float, float] = (0.02, 0.05, 0.10)) -> dict[str, float]:
    """
    Compute binary classification metrics with explicit probability thresholds.

    Threshold-independent metrics:
      - ROC-AUC
      - Brier Score
      - Precision
      - Recall
      - F1 (binary and macro average)
      - Accuracy and balanced accuracy

    Parameters
    ----------
    proba_predictions : array-like of shape (n_samples,)
        Predicted probabilities for the positive class.
    label : array-like of shape (n_samples,)
        Ground-truth binary labels (0 or 1).
    dataset : str, optional
        If provided, prints a header.
    thresholds : tuple[float, ...]
        Probability thresholds to evaluate.

    Returns
    -------
    dict[str, float]
        Flat dictionary of metrics for easy printing/logging.
    """
    if dataset is not None:
        print('#' * 50)
        print("Performance on " + dataset + " dataset.")
        print('#' * 50)

    proba_predictions = np.asarray(proba_predictions, dtype=float)
    label = np.asarray(label, dtype=int)

    metrics: dict[str, float] = {
        "ROC-AUC": roc_auc_score(label, proba_predictions),
        "Brier Score": brier_score_loss(label, proba_predictions),
        "Precision": precision_score(label, predictions, pos_label=1, zero_division=0),
        "Recall": recall_score(label, predictions, pos_label=1, zero_division=0),
        "F1": f1_score(label, predictions, pos_label=1, average="binary", zero_division=0),
        "F1 Macro": f1_score(label, predictions, average="macro", zero_division=0),
        "Accuracy": accuracy_score(label, predictions),
        "Balanced Accuracy": balanced_accuracy_score(label, predictions),
    }

    # risk stratification
    prevalence = float(label.mean())
    metrics["Prevalence"] = prevalence
    proba = np.asarray(proba_predictions, dtype=float)

    t1, t2, t3 = risk_bins

    tier_defs = [
        ("Low",       (proba < t1)),
        ("Moderate",  ((proba >= t1) & (proba < t2))),
        ("High",      ((proba >= t2) & (proba < t3))),
        ("Very_High",  (proba >= t3)),
    ]

    for tier_name, mask in tier_defs:
        n = int(mask.sum())
        n_pos = int(label[mask].sum()) if n > 0 else 0
        event_rate = (n_pos / n) if n > 0 else np.nan
        rel_risk = (event_rate / prevalence) if (n > 0 and prevalence > 0) else np.nan

        metrics[f"{tier_name}.n"] = float(n)
        metrics[f"{tier_name}.n_pos"] = float(n_pos)
        metrics[f"{tier_name}.event_rate"] = float(event_rate) if not np.isnan(event_rate) else np.nan
        metrics[f"{tier_name}.relative_risk"] = float(rel_risk) if not np.isnan(rel_risk) else np.nan

    return metrics


def compute_batch_size(param: argparse.Namespace) -> Tuple[int, int]:
    """
    Compute **per-device** train/eval batch sizes from global settings, validating divisibility.


    Parameters
    ----------
    param : argparse.Namespace
        Must define:
        - `train_batch_size` (int): global training batch size (effective batch).
        - `eval_batch_size`  (int): global evaluation batch size.
        - `gradient_accumulation_step` (int): accumulation steps.

    Returns
    -------
    tuple[int, int]
        `(train_batch_per_device, eval_batch_per_device)`
    """

    num_gpus = torch.cuda.device_count()

    # training batch
    train_denominator = num_gpus * param.gradient_accumulation_step
    if param.train_batch_size % train_denominator != 0:
        raise ValueError(
            f"Invalid configuration: train_batch_size ({param.train_batch_size}) "
            f"is not divisible by the product of num_gpus ({num_gpus}) and "
            f"GRADIENT_ACCUMULATION_STEPS ({param.gradient_accumulation_step}), which is {train_denominator}. "
            f"Please choose a GLOBAL_TRAIN_BATCH_SIZE that is a multiple of {train_denominator}."
        )
    train_batch_per_device = param.train_batch_size // train_denominator

    # evaluation batch
    eval_denominator = num_gpus
    if param.eval_batch_size % eval_denominator != 0:
        raise ValueError(
            f"Invalid configuration: eval_batch_size ({param.eval_batch_size}) "
            f"is not divisible by num_gpus ({num_gpus}). "
            f"Please choose a eval_batch_size that is a multiple of {num_gpus}."
        )
    
    eval_batch_per_device = param.eval_batch_size // eval_denominator

    print(f"Discovered {num_gpus} GPUs.")
    print(f"Global Train Batch Size: {param.train_batch_size}")
    print(f"Gradient Accumulation Steps: {param.gradient_accumulation_step}")
    print(f"=> Computed Per-Device Train Batch Size: {train_batch_per_device}")
    print(f"Global Eval Batch Size: {param.eval_batch_size}")
    print(f"=> Computed Per-Device Eval Batch Size: {eval_batch_per_device}")

    return train_batch_per_device, eval_batch_per_device


def create_one_global_text_feature(row: pd.Series, param: argparse.Namespace) -> str:
    """
    Build a single Markdown-style text field by concatenating all **non-label** columns
    from a DataFrame row.

    For each column `col` in `row` except `param.label`, this function appends a section:
    `## {col}\n\n{value}\n\n`. Sections are emitted in the same order as the row’s columns.

    Parameters
    ----------
    row : pandas.Series
        A single record from the dataset. Keys are column names; values are the row entries.
    param : argparse.Namespace
        Configuration object with at least `label` (str), the name of the target column to skip.

    Returns
    -------
    str
        Concatenated Markdown text of the form:
        "## col1\\n\\nvalue1\\n\\n## col2\\n\\nvalue2\\n\\n...".

    """

    global_text = []
    for col, value in row.items():
        if col != f"LABEL_{param.label}":
            text_to_print = col.removeprefix("FEATURE_")
            global_text.append(f"## {text_to_print}\n\n{value}\n\n")

    return "".join(global_text)


def logit(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Numerically-stable logit transform."""
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))




 
SHAP_STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#222222", "axes.linewidth": 0.6, "text.color": "#222222",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "pdf.fonttype": 42, "svg.fonttype": "none",
}
LOW, MID, HIGH = "#3d5f8a", "#c9c3d1", "#b8433a"            # low -> high feature value
SHAP_CMAP = LinearSegmentedColormap.from_list("shap_muted", [LOW, MID, HIGH])
BAR_COLOR, NAN_COLOR, ZERO_LINE = "#3d5f8a", "#bdbdbd", "#9a9a9a"
 
 
def find_multihot_groups(columns, data, prefix="FEATURE_"):
    """Binary columns sharing a stem 'FEATURE_<name>_<value>' with >= 2 members -> {name: [columns]}."""
    groups = {}
    for col in columns:
        m = re.match(rf"{prefix}(.+)_([^_]+)$", col)
        if m and set(pd.unique(data[col].dropna())) <= {0, 1, True, False}:
            groups.setdefault(m.group(1), []).append(col)
    return {k: v for k, v in groups.items() if len(v) >= 2}
 
 
def pretty_name(col, groups, prefix="FEATURE_", rename=None):
    """'FEATURE_enrollmentCount' -> 'Enrollment count'; 'FEATURE_phases_PHASE3' -> 'Phases: PHASE3'."""
    if rename and col in rename:
        return rename[col]
    for stem, members in groups.items():
        if col in members:
            value = col[len(prefix) + len(stem) + 1:]
            return f"{pretty_name(prefix + stem, {}, prefix, rename)}: {value}"
    name = col[len(prefix):] if col.startswith(prefix) else col
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
    return name[:1].upper() + name[1:].lower() if name else col
 
 
def _beeswarm_offsets(x, row_height=0.4, nbins=100):
    """Vertical offsets so that points with similar SHAP values do not overlap (shap-style)."""
    order = np.argsort(x)
    bins = np.round(nbins * (x - x.min()) / (np.ptp(x) + 1e-8)).astype(int)
    offsets = np.zeros(len(x))
    last_bin, layer = -1, 0
    for i in order:
        layer = layer + 1 if bins[i] == last_bin else 0
        last_bin = bins[i]
        offsets[i] = np.ceil(layer / 2) * (1 if layer % 2 else -1)
    if np.abs(offsets).max() > 0:
        offsets *= row_height / np.abs(offsets).max()
    return offsets
 
 
def plot_shap_summary(shap_values, X, path=None, max_display=15, prefix="FEATURE_", rename=None,
                      figsize=(7.0, None), max_points=5000, seed=0):
    """
    Two-panel SHAP summary: (a) mean |SHAP| per feature, (b) beeswarm of per-trial SHAP values
    coloured by feature value. Multi-hot indicators are shown individually ('Phases: PHASE3').
    Returns (fig, ranking, grouped_ranking).
    """
    groups = find_multihot_groups(X.columns, X, prefix)
    names = [pretty_name(c, groups, prefix, rename) for c in X.columns]
 
    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = pd.DataFrame({"feature": X.columns, "label": names, "mean_abs_shap": mean_abs}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
 
    # grouped importance: per-trial sum of the SHAP values of a group's indicators (TreeSHAP additivity)
    col_idx = {c: i for i, c in enumerate(X.columns)}
    grouped_cols = {c for members in groups.values() for c in members}
    rows = [(c, pretty_name(c, {}, prefix, rename), mean_abs[col_idx[c]]) for c in X.columns if c not in grouped_cols]
    for stem, members in groups.items():
        summed = shap_values[:, [col_idx[c] for c in members]].sum(axis=1)
        rows.append((prefix + stem, pretty_name(prefix + stem, {}, prefix, rename), np.abs(summed).mean()))
    grouped_ranking = pd.DataFrame(rows, columns=["feature", "label", "mean_abs_shap"]) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
 
    top = ranking.head(max_display)
    idx = [col_idx[c] for c in top.feature][::-1]               # most important at the top
    labels = list(top.label)[::-1]
    height = figsize[1] or 0.24 * len(idx) + 0.9
 
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(X), size=min(max_points, len(X)), replace=False)
 
    with plt.rc_context(SHAP_STYLE):
        fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(figsize[0], height), sharey=True,
                                             gridspec_kw=dict(width_ratios=[1, 2.2]))
        y = np.arange(len(idx))
 
        # (a) mean |SHAP|
        ax_bar.barh(y, mean_abs[idx], height=0.62, color=BAR_COLOR)
        ax_bar.set_yticks(y, labels)
        ax_bar.set_xlabel("Mean |SHAP value|")
        ax_bar.tick_params(axis="y", length=0)
 
        # (b) beeswarm
        ax_bee.axvline(0, color=ZERO_LINE, lw=0.7, zorder=0)
        for row, j in enumerate(idx):
            sv = shap_values[sub, j]
            val = pd.to_numeric(X.iloc[sub, j], errors="coerce").to_numpy(dtype=float)
            lo, hi = np.nanpercentile(val, [5, 95]) if np.isfinite(val).any() else (0, 1)
            if hi <= lo:
                lo, hi = np.nanmin(val), np.nanmax(val)
            norm = np.clip((val - lo) / (hi - lo + 1e-12), 0, 1)
            yy = row + _beeswarm_offsets(sv)
            nan = ~np.isfinite(val)
            ax_bee.scatter(sv[nan], yy[nan], s=2.5, color=NAN_COLOR, lw=0, rasterized=True)
            ax_bee.scatter(sv[~nan], yy[~nan], s=2.5, c=norm[~nan], cmap=SHAP_CMAP, vmin=0, vmax=1,
                           lw=0, rasterized=True)
        ax_bee.set_xlabel("SHAP value (impact on predicted log-odds)")
        ax_bee.tick_params(axis="y", length=0)
 
        sm = plt.cm.ScalarMappable(cmap=SHAP_CMAP); sm.set_array([0, 1])
        cb = fig.colorbar(sm, ax=ax_bee, fraction=0.025, pad=0.02, aspect=30)
        cb.set_ticks([0, 1], labels=["Low", "High"]); cb.ax.tick_params(length=0, labelsize=7)
        cb.outline.set_visible(False); cb.set_label("Feature value", fontsize=7, labelpad=-4)
 
        for ax, letter in [(ax_bar, "a"), (ax_bee, "b")]:
            ax.text(0 if ax is ax_bee else -0.02, 1.0, letter, transform=ax.transAxes,
                    fontsize=10, fontweight="bold", va="bottom", ha="right" if ax is ax_bar else "left")
        ax_bar.set_ylim(-0.7, len(idx) - 0.3)
        fig.tight_layout(w_pad=1.0)
        if path:
            fig.savefig(f"{path}.pdf", dpi=600, bbox_inches="tight")
            fig.savefig(f"{path}.png", dpi=600, bbox_inches="tight")
    return fig, ranking, grouped_ranking

    