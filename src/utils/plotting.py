"""Plotting utilities for table-detection / table-structure-recognition benchmarks.

Usage:
    python plotting.py --type all --all pub.json arx.json brgm.json icdar.json \
        --name merge_fig7 --save_dir ./test/
    python plotting.py --type tradeoff2 --config_file ./results.csv --name Top
    python plotting.py --type conf --files <result1.json> <result2.json> ...
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import defaultdict
from typing import Iterable

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import PrecisionRecallDisplay
from tqdm import tqdm

from plot_helpers import plot_model_tradeoff

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASETS = ["PubTables", "Table-arXiv", "Table-BRGM", "ICDAR-2013"]
DATASET_KEYS = ["PUB", "ARX", "BRGM", "ICDAR"]

METRIC_LABELS = ["score", "iou", "top", "con", "teds"]
METRIC_DISPLAY = ["Topology", "Content", "TEDS"]

# model_key -> [display_name, color, has_score_curve]
MODELS_RAW: dict[str, list] = {
    "mathpix": ["Mathpix", "#44AA99", False],
    "tatr": ["TATR", "#DC050C", True],
    "xy": ["XY", "#E8601C", True],
    "vgt": ["VGT", "#F4A736", True],
    "plum": ["PDFPlumber", "#CAE0AB", False],
    "cam": ["Camelot", "#CAE0AB", False],
    "pymu": ["PyMuPDF", "#CAE0AB", False],
    "grobid": ["Grobid", "#4EB265", False],
    "doc": ["Docling", "#F7F056", False],
    "qwen": ["Qwen2.5-VL", "#C5DBF1", False],
    "gpt": ["GPT-4.1", "#337DC7", False],
    "gemini": ["Gemini 2.5 Pro", "#0D3E80", False],
    "pedia": ["TabPedia", "#E6D5EB", False],
    "monkey": ["MonkeyOCR", "#5C1450", False],
    "got": ["GOT", "#C078C5", False],
}

MARKERS: dict[str, str] = {
    "doc": "D",
    "grobid": "o",
    "plum": "s",
    "cam": "d",
    "pymu": "p",
    "monkey": "^",
    "pedia": "<",
    "got": ">",
    "qwen": "X",
    "gpt": "*",
    "gemini": "P",
    "mathpix": "h",
}

# Rough relative compute / size weights for the tradeoff plot bubble sizes.
SIZES: dict[str, float] = {
    "tatr": 20 * 4**3,
    "xy": 20 * 4**3,
    "doc": 20 * 4**3 * 1.25,
    "vgt": 20 * 4**3 * 1.5,
    "plum": 20,
    "cam": 20,
    "pymu": 20 * 2,
    "grobid": 80,
    "monkey": 20 * 4**3.5,
    "pedia": 20 * 4**3.5 * 1.3,
    "got": 20 * 4**3.5 * 3,
    "qwen": 20 * 4**3.5 * 2,
    "mathpix": 20 * 4**3.5 * 2,
    "gemini": 20 * 4**3.5 * 4,
    "gpt": 20 * 4**3.5 * 4,
}


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.item()
        return super().default(obj)


def save_json(obj, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, cls=NpEncoder)


def load_results(path: str) -> dict:
    with open(path, "r") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _weighted_terms(predictions: np.ndarray, threshold_col: int, value_col: int | None):
    """Returns (tp_mask, J5) used by both cumulative and pointwise PR computations."""
    score = predictions[:, threshold_col]
    if value_col is None:
        tp_mask = (score >= 0.5).astype(float)
        j5 = (4 / 3) * (score**2 - 0.25) * tp_mask
    else:
        weight = np.abs(predictions[:, value_col])
        tp_mask = (score >= 0.5) * weight
        j5 = (4 / 3) * (score**2 - 0.25) * (score >= 0.5) * weight
    return tp_mask, j5


def compute_precision_recall(
    predictions: np.ndarray,
    threshold_col: int,
    value_col: int | None = None,
    ground_truths: float = 1.0,
    max_e: bool = False,
    cumulative: bool = True,
):
    """Compute precision/recall arrays.

    Args:
        predictions: rows are predictions, expected to be pre-sorted by score desc.
        threshold_col: column used for the >= 0.5 TP rule.
        value_col: optional column used to weight TPs (for TSR metrics).
        ground_truths: total number of positives (denominator of recall).
        max_e: also include the J5 weighted curve in the returned list.
        cumulative: if True returns sweep arrays (np.cumsum); if False returns
            scalar precision/recall at the final threshold.

    Returns:
        (precisions, recalls) — lists of arrays (or scalars when cumulative=False).
    """
    tp_mask, j5 = _weighted_terms(predictions, threshold_col, value_col)
    reduce = np.cumsum if cumulative else np.sum

    tp = reduce(tp_mask, axis=0)
    fp = reduce(1 - tp_mask, axis=0)
    j5_total = reduce(j5, axis=0)

    sources = [tp, j5_total] if max_e else [tp]

    precisions, recalls = [], []
    for s in sources:
        precisions.append(s / (tp + fp + 1e-10))
        recalls.append(s / ground_truths)
    return precisions, recalls


def compute_average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    order = np.argsort(recall)
    r, p = np.asarray(recall)[order], np.asarray(precision)[order]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def f1_score(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall + 1e-10)


def decreasing(p: np.ndarray, r: np.ndarray):
    """Make precision monotonically non-increasing in recall (standard PR fix)."""
    order = np.argsort(r)
    r, p = r[order], p[order]
    for k in range(len(p) - 2, -1, -1):
        p[k] = max(p[k], p[k + 1])
    return p, r


# ---------------------------------------------------------------------------
# Plot primitives
# ---------------------------------------------------------------------------


def iso_f1(ax) -> None:
    """Draw the standard iso-F1 reference curves on a PR axis."""
    for f in np.linspace(0.2, 0.8, num=4):
        x = np.linspace(0.01, 1)
        y = f * x / (2 * x - f)
        ax.plot(x[y >= 0], y[y >= 0], color="gray", alpha=0.25)


def plot_pr_curve(ax, recall, precision, *, color, linestyle, a=1.0, linewidth=2):
    display = PrecisionRecallDisplay(recall=recall, precision=precision)
    display.plot(
        ax=ax, color=color, linestyle=linestyle, linewidth=linewidth, zorder=1, alpha=a
    )
    return display


def style_pr_axes(ax) -> None:
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.25)
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle="-", linewidth=0.25, alpha=0.15)


# ---------------------------------------------------------------------------
# PR plotting: detection (TD) and TSR (TE)
# ---------------------------------------------------------------------------


def _split_models(params: dict) -> tuple[dict, dict]:
    """Return (curve_models, scatter_models) keyed by name -> raw eval dict."""
    curves, scatters = {}, {}
    for name, li in params["models"].items():
        results = li[-1]
        bucket = curves if li[2] else scatters
        labels = METRIC_LABELS if li[2] else METRIC_LABELS[1:]
        bucket[name] = {k: results["all"][k] for k in labels}
    return curves, scatters


def plot_pr_detection(ax, curve_models, scatter_models, params, gt, linewidth=2):
    """Bbox-IoU PR: curves for score-capable models, scatter for the rest."""
    iso_f1(ax)

    for name, preds in curve_models.items():
        pred_arr = np.array(
            sorted(np.array(list(preds.values())).T, key=lambda x: x[0], reverse=True)
        )
        pre, rec = compute_precision_recall(
            pred_arr,
            threshold_col=1,
            ground_truths=gt,
            max_e=False,
        )
        for i, (p, r) in enumerate(zip(pre, rec)):
            p, r = decreasing(p, r)
            plot_pr_curve(
                ax,
                r,
                p,
                color=params["models"][name][1],
                linestyle=params["linestyle"][i],
                linewidth=linewidth,
            )
            # print(name, compute_average_precision(p, r))

    for name, preds in scatter_models.items():
        pred_arr = np.array(
            sorted(np.array(list(preds.values())).T, key=lambda x: x[0], reverse=True)
        )
        gt_eff = 47744 if (name in ("gemini", "gpt") and gt == 55990) else gt
        ps, rs = compute_precision_recall(
            pred_arr,
            threshold_col=0,
            ground_truths=gt_eff,
            max_e=False,
            cumulative=False,
        )
        for i, (p, r) in enumerate(zip(ps, rs)):
            ax.scatter(
                r,
                p,
                color=params["models"][name][1],
                marker=params["markers2"][name],
                s=100 * linewidth,
                linewidths=2,
                zorder=2,
                alpha=(1.0 if i == 0 else 0.5),
                edgecolors="black",
            )
            # print(name, f1_score(p, r))


def _process_curve_block(curve_models, gt, params, ax, res, type_tsr):
    """Plot the weighted-TSR PR curves and record F1/AP per model."""
    if isinstance(type_tsr, int):
        type_tsr = [type_tsr]

    for name, preds in curve_models.items():
        pred_arr = np.array(
            sorted(np.array(list(preds.values())).T, key=lambda x: x[0], reverse=True)
        )

        # Raw F1 baseline
        pre, rec = compute_precision_recall(pred_arr, threshold_col=1, ground_truths=gt)
        p, r = decreasing(*(pre[0], rec[0]))
        f1 = 2 * p * r / (p + r + 1e-10)
        res[name]["Raw"] = [float(np.max(f1))]

        # Weighted curves
        for col in type_tsr:
            pre, rec = compute_precision_recall(
                pred_arr,
                threshold_col=1,
                value_col=col,
                ground_truths=gt,
            )
            p, r = decreasing(*(pre[0], rec[0]))
            curve = plot_pr_curve(
                ax,
                r,
                p,
                color=params["models"][name][1],
                linestyle="solid",
                linewidth=3,
            ).line_.get_xydata()
            r_c, p_c = curve[:, 0], curve[:, 1]
            p_c[-1] = p_c[-2]
            res[name][params["typePR"][col - 2]] = [compute_average_precision(p_c, r_c)]
    return res


def _process_scatter_block(scatter_models, gt, params, ax, res, type_tsr):
    """Plot the scatter-only TSR points and record F1 per model."""
    if isinstance(type_tsr, int):
        type_tsr = [type_tsr]

    for name, preds in scatter_models.items():
        gt_eff = 47744 if (name in ("gemini", "gpt") and int(gt) == 55990) else gt
        pred_arr = np.array(
            sorted(np.array(list(preds.values())).T, key=lambda x: x[0], reverse=True)
        )

        ps, rs = compute_precision_recall(
            pred_arr, threshold_col=0, ground_truths=gt_eff, cumulative=False
        )
        po, ro = ps[0], rs[0]
        res[name]["Raw"] = [f1_score(po, ro)]

        for col in type_tsr:
            ps, rs = compute_precision_recall(
                pred_arr,
                threshold_col=0,
                value_col=col - 1,
                ground_truths=gt_eff,
                cumulative=False,
            )
            p, r = ps[0], rs[0]
            if name == "pedia":
                res[name][params["typePR"][col - 2]] = [f1_score(po, ro)]
                continue
            res[name][params["typePR"][col - 2]] = [f1_score(p, r)]
            ax.scatter(
                r,
                p,
                color=params["models"][name][1],
                marker=params["markers2"][name],
                s=300,
                linewidths=2,
                zorder=2,
                edgecolors="black",
            )
    return res


# ---------------------------------------------------------------------------
# Composite PR figures
# ---------------------------------------------------------------------------


def _td_te_label(metric_idx: int) -> tuple[str, str]:
    """Return (y_label, x_label) for the TE panels of figure 7."""
    name = {2: r"\mathrm{Top}", 3: r"\mathrm{Con}", 4: r"\mathrm{TEDS}"}[metric_idx]
    return rf"$P^{{{name}}}$", rf"$R^{{{name}}}$"


def _legend_models(params, names: Iterable[str], style: str):
    """Build the model legend handles in line ("line") or marker ("marker") style."""
    handles = []
    for name in names:
        color = params["models"][name][1]
        label = params["models"][name][0]
        if style == "line":
            handles.append(
                Line2D([0], [0], lw=5, linestyle="solid", color=color, label=label)
            )
        else:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=params["markers2"][name],
                    color=color,
                    linestyle="None",
                    markersize=15,
                    markeredgecolor="black",
                    markeredgewidth=2,
                    label=label,
                )
            )
    return handles


def prtest_all(args, param, metric_idx: int, *, include_te: bool = True):
    """Combined PR figure across the 4 datasets (TD + optional TE rows)."""
    if include_te:
        fig, axes = plt.subplots(2, 4, figsize=(28, 14), sharey=True, sharex=True)
        td_idx, te_idx = [0, 1, 4, 5], [2, 3, 6, 7]
    else:
        fig, axes = plt.subplots(1, 4, figsize=(28, 7), sharey=True, sharex=True)
        td_idx, te_idx = [0, 1, 2, 3], []
    axes = axes.flatten()

    # --- TD row(s) -------------------------------------------------------
    for i, ax in enumerate(axes[td_idx]):
        if i >= len(param):
            print(f"Warning: only {len(param)} params for axis {i}")
            break
        params = param[i]
        curves, scatters = _split_models(params)
        plot_pr_detection(ax, curves, scatters, params, int(params["gt"]), linewidth=3)
        ax.set_title(params["dataset"][i])
        style_pr_axes(ax)

    axes[td_idx[0]].set_ylabel("Precision")
    axes[td_idx[2]].set_ylabel("Precision")
    axes[td_idx[2]].set_xlabel("Recall")
    axes[td_idx[3]].set_xlabel("Recall")

    # --- TE row(s) -------------------------------------------------------
    res = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    if include_te:
        for i, ax in enumerate(axes[te_idx]):
            if i >= len(param):
                break
            params = param[i]
            curves, scatters = _split_models(params)
            iso_f1(ax)
            res[i] = _process_scatter_block(
                scatters, int(params["gt"]), params, ax, res[i], metric_idx
            )
            res[i] = _process_curve_block(
                curves, int(params["gt"]), params, ax, res[i], metric_idx
            )
            ax.set_title(params["dataset"][i])
            style_pr_axes(ax)

        y_lab, x_lab = _td_te_label(metric_idx)
        axes[te_idx[0]].set_ylabel(y_lab)
        axes[te_idx[2]].set_ylabel(y_lab)
        axes[te_idx[2]].set_xlabel(x_lab)
        axes[te_idx[3]].set_xlabel(x_lab)

        fig.add_artist(
            plt.Line2D(
                [0.51, 0.51],
                [0.05, 0.90],
                color="black",
                lw=1.5,
                linestyle="--",
                transform=fig.transFigure,
            )
        )

    # --- Legend ----------------------------------------------------------
    params = param[1]
    order = [m for m in params["markers2"] if m in params["models"]]
    handles = (
        _legend_models(params, ["tatr", "xy", "vgt"], style="line")
        + _legend_models(params, order, style="marker")
        + [
            Line2D(
                [0],
                [0],
                lw=3,
                linestyle="solid",
                label=r"iso-$F_1$",
                color="gray",
                alpha=0.25,
            )
        ]
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=8,
        markerscale=1.5,
        columnspacing=1,
        handlelength=1.5,
        handletextpad=0.3,
        borderaxespad=0.2,
        labelspacing=0.2,
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    suffix = f"_{metric_idx - 2}" + ("" if include_te else "_test")
    out = (
        f"{args.save_dir}{args.name}{suffix}.pdf"
        if not include_te
        else f"{args.name}{suffix}.pdf"
    )
    plt.savefig(out, format="pdf", bbox_inches="tight", dpi=150)
    plt.close("all")
    return res


def prtest_te(args, param, metric_idx=2, *, save=True, table=False):
    """TE-only 2x2 figure (used for the icdar+pub+arx+brgm panel)."""
    cols = [2, 3, 4] if table else metric_idx
    res = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    fig, axes = plt.subplots(2, 2, figsize=(15, 15), sharey=True, sharex=True)
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i >= len(param):
            break
        params = param[i]
        curves, scatters = _split_models(params)
        iso_f1(ax)
        res[i] = _process_scatter_block(
            scatters, int(params["gt"]), params, ax, res[i], cols
        )
        res[i] = _process_curve_block(
            curves, int(params["gt"]), params, ax, res[i], cols
        )
        ax.set_title(params["dataset"][i])
        style_pr_axes(ax)

    if table:
        return res

    label = params["typePR"][cols]
    axes[0].set_ylabel(f"Precision {label}")
    axes[2].set_ylabel(f"Precision {label}")
    axes[2].set_xlabel(f"Recall {label}")
    axes[3].set_xlabel(f"Recall {label}")

    if save:
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(
            f"{args.save_dir}{args.name}_tsr.pdf", format="pdf", bbox_inches="tight"
        )
    plt.close("all")
    return res


# ---------------------------------------------------------------------------
# Calibration histograms
# ---------------------------------------------------------------------------


def _compute_calibration(file, n_bins: int = 10):
    """Return (acc, conf, bin_counts, ECE) for a single eval file."""
    score = np.array(file["all"]["score"])
    iou = np.array(file["all"]["iou"])
    tp_scores = score[iou >= 0.5]
    fp_scores = score[iou < 0.5]

    edges = np.linspace(0, 1, n_bins + 1)
    T = np.zeros(n_bins)
    F = np.zeros(n_bins)
    C = np.zeros(n_bins)
    for s in tp_scores:
        i = min(n_bins - 1, int(s * n_bins))
        T[i] += 1
        C[i] += s
    for s in fp_scores:
        i = min(n_bins - 1, int(s * n_bins))
        F[i] += 1
        C[i] += s
    counts = T + F
    safe = np.where(counts > 0, counts, 1)
    acc = T / safe
    conf = C / safe
    ece = float((np.abs(acc - conf) * counts).sum() / counts.sum())
    return acc, conf, counts, ece


def _plot_calibration_panel(ax, acc, counts, color):
    centers = np.linspace(0.05, 0.95, len(acc))
    ax.bar(centers, acc, width=0.1, color=color, edgecolor="black")
    ax.bar(
        centers, centers, width=0.1, facecolor="none", hatch="///", edgecolor="black"
    )
    ax.plot(
        np.linspace(0, 1, len(counts)),
        counts / counts.max(),
        color="yellow",
        linewidth=1,
        path_effects=[pe.Stroke(linewidth=2, foreground="black"), pe.Normal()],
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.25)
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle="-", linewidth=0.25, alpha=0.15)


def conf_grid(files, args, models_raw):
    """4x2 stacked calibration grid: 4 datasets x [tatr, xy, vgt, monkey]."""
    fig, axes = plt.subplots(2, 8, figsize=(20, 6), sharex=True, sharey=True)
    axes = axes.flatten()
    keys = ["tatr", "xy", "vgt", "monkey"]

    for i, ax in enumerate(axes):
        model = keys[i % 4]
        acc, _, counts, ece = _compute_calibration(files[i])
        print(f"{model}: D-ECE={ece:.3f}")
        _plot_calibration_panel(ax, acc, counts, models_raw[model][1])

    for i in range(8, 16):
        axes[i].set_xlabel("Confidence")
    axes[0].set_ylabel("Precision")
    axes[8].set_ylabel("Precision")

    legend = [
        Patch(facecolor=models_raw[m][1], edgecolor="black", label=models_raw[m][0])
        for m in keys
    ] + [
        Patch(
            facecolor="none",
            hatch="///",
            edgecolor="black",
            label="Perfect calibration",
        ),
        Line2D(
            [0],
            [0],
            color="yellow",
            linestyle="solid",
            linewidth=2,
            label="Confidence distribution",
            path_effects=[pe.Stroke(linewidth=3, foreground="black"), pe.Normal()],
        ),
    ]

    fig.text(0.24, 0.875, "PubTables", weight="bold")
    fig.text(0.72, 0.875, "Table-arXiv", weight="bold")
    fig.text(0.235, 0.475, "Table-BRGM", weight="bold")
    fig.text(0.72, 0.475, "ICDAR-2013", weight="bold")
    fig.add_artist(
        plt.Line2D(
            [0.515, 0.515],
            [0.1, 0.90],
            color="black",
            lw=1.5,
            linestyle="--",
            transform=fig.transFigure,
        )
    )
    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=len(legend),
        columnspacing=1,
        handlelength=1.5,
        handletextpad=0.3,
        borderaxespad=0.2,
        labelspacing=0.3,
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(
        f"test_{args.save_dir}{args.name}_3.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=150,
    )


# ---------------------------------------------------------------------------
# Jaccard plot (bbox IoU vs content-Jaccard, with marginal densities)
# ---------------------------------------------------------------------------


def _jaccard_panel(index, gs, fig, files_curves, files_scatters, params):
    nn = len(files_curves) // 2
    ng = len(files_scatters) // 2
    colors = params["colors"] + params["colors_g"]

    iou_files = files_curves[:nn] + files_scatters[:ng]
    jacc_files = files_curves[nn:] + files_scatters[ng:]

    def to_rows(files_):
        return [
            np.array(
                list(
                    zip(f["all"]["iou"], f["all"]["img_name"][0], f["all"]["idx_pred"])
                ),
                dtype=object,
            )
            for f in files_
        ]

    iou_rows = to_rows(iou_files)
    jacc_rows = to_rows(jacc_files)

    ax_main = fig.add_subplot(gs[1:, :-1])
    ax_x = fig.add_subplot(gs[0, :-1])
    ax_y = fig.add_subplot(gs[1:, -1])

    # Plot is drawn from back to front
    iou_rows, jacc_rows = iou_rows[::-1], jacc_rows[::-1]
    zorder_map = [6, 4, 5, 3, 0, 2, 1, 7]

    confusion = np.zeros(4)
    for j in range(nn + ng):
        li, lj = jacc_rows[j], iou_rows[j]
        keys_li = {(r[1], r[2]) for r in li}
        keys_lj = {(r[1], r[2]) for r in lj}
        common = keys_li & keys_lj

        jacc = np.array([r[0] for r in li if (r[1], r[2]) in common], dtype=object)
        iou = np.array([r[0] for r in lj if (r[1], r[2]) in common], dtype=object)

        ax_main.scatter(
            iou, jacc, s=5, alpha=0.05, color=colors[j], zorder=zorder_map[j]
        )

        # Marginal histograms
        for vals, ax, fill_fn in (
            (iou, ax_x, ax_x.fill_between),
            (jacc, ax_y, ax_y.fill_betweenx),
        ):
            counts, bins = np.histogram(vals, bins=100)
            counts = counts / counts.max() if counts.max() > 0 else counts
            centers = 0.5 * (bins[:-1] + bins[1:])
            if ax is ax_x:
                ax.plot(centers, counts, linewidth=0.5, color=colors[j])
                fill_fn(
                    centers.astype(float),
                    counts.astype(float),
                    color=colors[j],
                    alpha=0.1,
                )
            else:
                ax.plot(counts, centers, linewidth=0.5, color=colors[j])
                fill_fn(
                    centers.astype(float),
                    0,
                    counts.astype(float),
                    color=colors[j],
                    alpha=0.1,
                )

        confusion += np.array(
            [
                ((iou >= 0.5) & (jacc < 0.5)).sum(),
                ((iou >= 0.5) & (jacc >= 0.5)).sum(),
                ((iou < 0.5) & (jacc < 0.5)).sum(),
                ((iou < 0.5) & (jacc >= 0.5)).sum(),
            ]
        )

    ax_main.set_xlim(0, 1)
    ax_main.set_aspect("equal", adjustable="box")
    ax_main.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.25)
    ax_main.minorticks_on()
    ax_main.grid(True, which="minor", linestyle="-", linewidth=0.25, alpha=0.15)

    ax_main.axhline(0.5, linestyle="dotted", color="black")
    ax_main.axvline(0.5, linestyle="dotted", color="black")
    ax_main.text(0.495, 0, "Threshold @ 50%", ha="left", rotation=90)
    ax_main.text(0, 0.505, "Threshold @ 50%", ha="left")
    ax_main.text(0.30, 0.55, f"{int(confusion[3])} FP", ha="left")
    ax_main.text(0.55, 0.55, f"{int(confusion[1])} TP", ha="left")
    ax_main.text(0.30, 0.45, f"{int(confusion[2])} TN", ha="left")
    ax_main.text(0.55, 0.45, f"{int(confusion[0])} FN", ha="left")

    ax_x.set_title(params["dataset"][(index + 1) % 3])
    ax_main.set_xlabel("Bounding box-based Jaccard index (IoU)")
    if index == 0:
        ax_main.set_ylabel("Content-based Jaccard index")

    for axis, lim_attr in ((ax_x, "set_xlim"), (ax_y, "set_ylim")):
        getattr(axis, lim_attr)(0, 1)
    ax_x.set_ylim(0, 1)
    ax_y.set_xlim(0, 1)
    for axis in (ax_x, ax_y):
        axis.grid(False)
        for s in axis.spines.values():
            s.set_visible(False)
        axis.set_xticks([])
        axis.set_yticks([])


def jaccard_all(files, files_g, args, params):
    fig = plt.figure(figsize=(18, 6))
    outer = fig.add_gridspec(1, 3)
    for i in tqdm(range(3), desc="jaccard panels"):
        gs = GridSpecFromSubplotSpec(
            4,
            4,
            subplot_spec=outer[i],
            height_ratios=[2, 4, 4, 4],
            width_ratios=[4, 4, 4, 2],
        )
        _jaccard_panel(
            i,
            gs,
            fig,
            files_g[i * 10 : (i + 1) * 10],
            files[i * 6 : (i + 1) * 6],
            params,
        )

    legend_curve = [
        Line2D(
            [0],
            [0],
            linestyle="None",
            marker="o",
            markersize=10,
            color=params["colors"][i],
            label=params["models"][i],
        )
        for i in range(3)
    ]
    legend_scatter = [
        Line2D(
            [0],
            [0],
            lw=1,
            linestyle="None",
            marker="o",
            markersize=10,
            color=params["colors_g"][i],
            label=params["models_g"][i],
        )
        for i in range(5)
    ]
    order = [3, 2, 0, 1, 4]
    legend_scatter = [x for _, x in sorted(zip(order, legend_scatter))]

    plt.rcParams.update({"legend.fontsize": 20})
    fig.legend(
        handles=legend_scatter + legend_curve,
        loc="upper center",
        ncol=8,
        columnspacing=1.5,
        handlelength=1.5,
        handletextpad=0.3,
        borderaxespad=0.2,
        labelspacing=0.3,
        frameon=False,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(
        f"{args.save_dir}{args.name}_NEWW_3x2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=150,
    )
    plt.close("all")


# ---------------------------------------------------------------------------
# TSR summary / table helpers
# ---------------------------------------------------------------------------


def generate_hist_tsr(args, param):
    """Bar chart of GriTS-Top, GriTS-Con and TEDS per (dataset, model)."""
    tsr_path = os.path.join(os.path.dirname(__file__), "TSR_json.json")
    with open(tsr_path, "r") as f:
        tsr_data = json.load(f)

    dataset_keys = list(param["dataset"].values())
    dataset_display = ["Pub", "arXiv", "FinTab", "BRGM", "ICDAR"]
    model_keys = list(param["models"].keys())
    model_display = [v[0] for v in param["models"].values()]
    colors = [v[1] for v in param["models"].values()]

    scores = np.zeros((3, len(dataset_keys), len(model_keys)))
    for di, dk in enumerate(dataset_keys):
        if dk not in tsr_data:
            continue
        for mi, mk in enumerate(model_keys):
            vals = tsr_data[dk].get(mk)
            if vals is None:
                continue
            for k in range(min(3, len(vals))):
                scores[k, di, mi] = vals[k]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4), sharey=True)
    bar_w = 0.8 / len(model_keys)
    x = np.arange(len(dataset_keys))

    for mi, ax in enumerate(axes):
        for j in range(len(model_keys)):
            ax.bar(
                x + j * bar_w,
                scores[mi, :, j],
                width=bar_w,
                edgecolor="black",
                label=model_display[j],
                color=colors[j],
            )
        ax.set_title(METRIC_DISPLAY[mi])
        ax.set_xticks(x + bar_w * (len(model_keys) - 1) / 2)
        ax.set_xticklabels(dataset_display)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        if mi == 0:
            ax.set_ylabel("Score")

    legend = [
        Patch(facecolor=v[1], edgecolor="black", label=v[0])
        for v in param["models"].values()
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=len(legend),
        handlelength=1,
        handletextpad=0.2,
        borderaxespad=0.1,
        labelspacing=0.2,
        columnspacing=1,
        frameon=False,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(
        os.path.join(args.save_dir, "BBOX_new_metrics_histogram_tsr2.pdf"), format="pdf"
    )


def print_table_results(
    table, models_order=None, columns_order=None, float_fmt="{:.2f}"
):
    """Pretty-print a {model: {metric: scalar|list}} mapping as an ASCII table."""
    if not table:
        print("No results to display.")
        return

    models = list(table) if models_order is None else list(models_order)
    if columns_order is None:
        cols = sorted({c for inner in table.values() for c in (inner or {})})
    else:
        cols = list(columns_order)

    def fmt(v):
        if v is None:
            return "-"
        try:
            if isinstance(v, (list, tuple, np.ndarray)):
                return float_fmt.format(float(np.nanmean(np.asarray(v, dtype=float))))
            return float_fmt.format(float(v))
        except Exception:
            return str(v)

    header = ["Model"] + cols
    rows = [[m] + [fmt((table.get(m) or {}).get(c)) for c in cols] for m in models]
    widths = [
        max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))
    ]

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(sep)
    print(
        "|" + "|".join(f" {header[i]:<{widths[i]}} " for i in range(len(header))) + "|"
    )
    print(sep)
    for r in rows:
        print("|" + "|".join(f" {r[i]:<{widths[i]}} " for i in range(len(r))) + "|")
    print(sep)


def data_frame(json_files):
    """Combine per-metric JSON files into a tidy multi-index DataFrame."""
    consolidated: dict = {}
    for path in json_files:
        with open(path) as f:
            data = json.load(f)
        for ds_id, models in data.items():
            for model, metrics in models.items():
                key = (DATASET_KEYS[int(ds_id)], model)
                entry = consolidated.setdefault(
                    key,
                    {
                        "dataset": DATASET_KEYS[int(ds_id)],
                        "model": model,
                    },
                )
                for metric, scores in metrics.items():
                    value = scores[0] if isinstance(scores, list) else scores
                    entry.setdefault(metric, round(value, 2))

    df = pd.DataFrame(consolidated.values()).set_index(["dataset", "model"])
    print(df)
    return df


# ---------------------------------------------------------------------------
# Tradeoff plot
# ---------------------------------------------------------------------------


def _df_to_res(df: pd.DataFrame) -> dict:
    """Convert the wide results.csv into the nested {ds: {model: {metric:[v]}}} form."""
    res: dict = {}
    name_to_idx = {k: str(i) for i, k in enumerate(DATASET_KEYS)}
    for _, row in df.iterrows():
        ds = str(row["dataset"]).upper()
        if ds not in name_to_idx:
            continue
        idx = name_to_idx[ds]
        res.setdefault(idx, {})
        model = str(row["model"]).strip()
        res[idx][model] = {
            c: [float(row[c]) if c in row and not pd.isna(row[c]) else 0.0]
            for c in ("Raw", "Topology", "Content", "TEDS")
        }
    return res


def _load_cost_table(path: str = "./benchmark_results_sum.csv") -> pd.DataFrame:
    """Load and augment the cost / latency table consumed by the tradeoff plot."""
    data = pd.read_csv(path)
    # Tabpedia at row 8 ran TSR twice (manually corrected)
    data.loc[data.index[8], "total_time_sec"] = (
        data.loc[data.index[8], "total_time_sec"] * 2 + (40 * 3600) * 2
    )
    data["price"] = (
        data["hardware"].apply(lambda x: 0.0832 if x == "cpu" else 2.50) / 3600
    )
    data["time_per_1k_pages"] = data["total_time_sec"]
    data["total_time_sec_divided"] = data["time_per_1k_pages"] * data["price"]

    extras = pd.DataFrame(
        [
            {
                "model": "gpt",
                "total_time_sec_divided": 0.00362052642 * 1000,
                "hardware": "n/a",
            },
            {
                "model": "gemini",
                "total_time_sec_divided": 0.0151687524 * 1000,
                "hardware": "n/a",
            },
            {
                "model": "mathpix",
                "total_time_sec_divided": 308 / 80000 * 1000,
                "hardware": "n/a",
            },
        ]
    )
    return pd.concat([data, extras], ignore_index=True)


def tradeoff_plot(args):
    """Per-dataset cost-vs-F1 tradeoff plots driven by results.csv."""
    df = pd.read_csv(args.config_file)
    res = _df_to_res(df)
    cost = _load_cost_table()

    metric_alias = {"Top": "Topology", "Con": "Content"}
    metric = metric_alias.get(args.name, args.name)

    for ds_idx, ds_models in res.items():
        params_models = {k: v for k, v in MODELS_RAW.items() if k in ds_models}
        ordered = list(params_models)

        scores = [ds_models[m][metric][0] for m in ordered]
        latencies = [
            (
                cost[cost["model"] == m]["total_time_sec_divided"].values[0]
                if m in cost["model"].values
                else 1
            )
            for m in ordered
        ]
        colors = [params_models[m][1] for m in ordered]

        plot_model_tradeoff(
            models=[params_models[m][0] for m in ordered],
            scores=scores,
            sizes=[SIZES[m] for m in ordered],
            latencies=latencies,
            colors=colors,
            logx=False,
            figsize=(15, 10),
            title=rf"Model tradeoff: $F_1^{{\mathrm{{{args.name}}}}}$ vs cost on {DATASETS[int(ds_idx)]}",
            xlabel="Cost (USD/1k pages) [log scale]",
            ylabel=rf"$F_1^{{\mathrm{{{args.name}}}}}$",
            name_plot=args.save_dir + args.name + DATASETS[int(ds_idx)],
            labels_visible=True,
        )


# ---------------------------------------------------------------------------
# Distribution heatmaps
# ---------------------------------------------------------------------------


def _rm_max(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the rows holding the single largest #rows and #columns values."""
    max_rows, max_cols = df["rows"].max(), df["columns"].max()
    return df[(df["rows"] != max_rows) & (df["columns"] != max_cols)]


def _dimension_bins(df: pd.DataFrame, name: str):
    if name == "arx":
        df = _rm_max(df)
    titles = {
        "pub": "PubTables",
        "arx": "Table-arXiv",
        "brgm": "Table-BRGM",
        "icdar": "ICDAR-2013",
    }
    bins = [
        np.arange(df["columns"].min(), df["columns"].max() + 2),
        np.arange(df["rows"].min(), df["rows"].max() + 2, 2),
    ]
    return df["columns"], df["rows"], "# Columns", "# Rows", titles[name], bins


def count_heatmaps():
    root = "/home/msoric/code/table-transformer/src/utils/count/"
    datasets = [
        (name, pd.read_csv(root + name + ".csv"))
        for name in ("icdar", "brgm", "arx", "pub")[::-1]
    ]

    global_max = 0
    for name, df in datasets:
        x, y, *_, bins = _dimension_bins(df, name)
        counts, _, _ = np.histogram2d(x, y, bins=bins)
        global_max = max(global_max, counts.max())

    fig, axes = plt.subplots(1, 4, figsize=(26, 6))
    norm = LogNorm(vmin=1, vmax=global_max)
    im = None
    for ax, (name, df) in zip(axes, datasets):
        x, y, xl, yl, title, bins = _dimension_bins(df, name)
        _, _, _, im = ax.hist2d(x + 1e-4, y + 1e-4, bins=bins, cmap="cool", norm=norm)
        ax.set_box_aspect(1)
        ax.set_aspect("auto")
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(color="white", linestyle="--", alpha=0.1)
    for ax in axes[1:]:
        ax.set_ylabel(None)

    fig.subplots_adjust(right=0.8)
    cbar = fig.colorbar(im, cax=fig.add_axes([0.82, 0.18, 0.01, 0.62]))
    cbar.set_label("Frequency")
    plt.savefig("normalized_heatmaps.pdf", format="pdf", bbox_inches="tight")


# ---------------------------------------------------------------------------
# Config / style
# ---------------------------------------------------------------------------

RC_PRESETS = {
    "default": {
        "font.family": "serif",
        "font.serif": "Linux Libertine",
        "font.size": 20,
        "axes.titlesize": 20,
        "axes.labelsize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 20,
        "figure.titlesize": 20,
    },
    "large": {
        "mathtext.fontset": "custom",
        "mathtext.rm": "Linux Libertine",
        "mathtext.it": "Linux Libertine:italic",
        "mathtext.bf": "Linux Libertine:bold",
        "font.family": "serif",
        "font.serif": ["Linux Libertine"],
        "font.size": 30,
        "axes.titlesize": 30,
        "axes.labelsize": 30,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 30,
        "figure.titlesize": 30,
    },
    "tradeoff": {
        "mathtext.fontset": "custom",
        "mathtext.rm": "Linux Libertine",
        "mathtext.it": "Linux Libertine:italic",
        "mathtext.bf": "Linux Libertine:bold",
        "font.family": "serif",
        "font.serif": ["Linux Libertine"],
        "font.size": 30,
        "axes.titlesize": 40,
        "axes.labelsize": 40,
        "xtick.labelsize": 30,
        "ytick.labelsize": 30,
        "legend.fontsize": 25,
        "figure.titlesize": 40,
        "xtick.major.size": 10,
        "xtick.minor.size": 10,
        "ytick.major.size": 10,
        "ytick.minor.size": 10,
    },
}


def use_rc(preset: str) -> None:
    plt.rcParams.update(RC_PRESETS[preset])


def build_params(file: str, args, cmd_args: dict) -> dict:
    """Load one per-dataset config JSON and assemble the `params` dict."""
    models = copy.deepcopy(MODELS_RAW)
    config_args = json.load(open(file, "rb"))
    for key, value in cmd_args.items():
        if key not in config_args or value is not None:
            config_args[key] = value
    args_obj = type("Args", (object,), config_args)
    with open(file, "r") as f:
        data = json.load(f)
    for name, path in data["files"].items():
        models[name].append(load_results(path))
    models_ = {k: v for k, v in models.items() if len(v) == 4}
    return {
        "linestyle": ["solid", "dotted", "dashdot"],
        "models": models_,
        "typePR": METRIC_DISPLAY,
        "typeIoU": ["@ 50 %", "E[0.5,1]"],
        "markers": ["o", "^", "D", "<", ">"],
        "markers2": MARKERS,
        "dataset": DATASETS,
        "gt": args_obj.gt,
    }, args_obj


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config_file", type=str)
    p.add_argument("--files", nargs="+")
    p.add_argument("--files_ns", nargs="+")
    p.add_argument("--type", type=str, required=True)
    p.add_argument("--save_dir", type=str, default="./")
    p.add_argument("--name", type=str, default="figure")
    p.add_argument("--decreasing", type=str)
    p.add_argument("--im", type=str)
    p.add_argument("--tok", type=bool)
    p.add_argument("--gt", nargs="+")
    p.add_argument("--l", type=int)
    p.add_argument("--dataset", type=str)
    p.add_argument("--all", nargs="+")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Command dispatch
# ---------------------------------------------------------------------------


def cmd_all(args, cmd_args):
    use_rc("large")
    param = []
    last_args = args
    for file in args.all:
        params, last_args = build_params(file, args, cmd_args)
        param.append(params)
    for metric_idx in range(2, 5):
        res = prtest_all(last_args, copy.deepcopy(param), metric_idx, include_te=True)
        save_json(res, f"output_fig/benchmark_results_te_{metric_idx}.json")

    data_frame(
        [
            "output_fig/benchmark_results_te_2.json",
            "output_fig/benchmark_results_te_3.json",
            "output_fig/benchmark_results_te_4.json",
        ]
    )


def cmd_expected(args, cmd_args):
    use_rc("large")
    param = []
    last_args = args
    for file in args.all:
        params, last_args = build_params(file, args, cmd_args)
        param.append(params)
    for metric_idx in range(2, 5):
        prtest_all(last_args, copy.deepcopy(param), metric_idx, include_te=False)


def cmd_te4(args, cmd_args):
    param, last_args = [], args
    for file in args.all:
        params, last_args = build_params(file, args, cmd_args)
        param.append(params)
    res = prtest_te(last_args, param, metric_idx=2, save=False, table=True)
    for ds_name, r in zip(DATASET_KEYS, res.values()):
        print(ds_name)
        print_table_results(
            r,
            models_order=param[0]["models"].keys(),
            columns_order=["Raw", "Topology", "Content", "TEDS"],
        )


def cmd_jaccard(args, _cmd_args):
    files = [load_results(p) for p in args.files]
    files_ns = [load_results(p) for p in args.files_ns]
    # NOTE: this branch requires `params` to be assembled from a config; left
    # to the caller to extend if needed.
    params = {
        "colors": ["#DC050C", "#E8601C", "#F4A736"],
        "colors_g": ["orange", "purple", "green", "brown", "pink"],
        "models": ["TATR", "XY", "VGT"],
        "models_g": ["GROBID", "PdfPlumber", "Camelot", "PyMuPDF", "Docling"],
        "dataset": DATASETS,
    }
    jaccard_all(files, files_ns, args, params)


def cmd_generate_tsr_hist(args, _cmd_args):
    files = [load_results(p) for p in args.files]
    files_ns = [load_results(p) for p in args.files_ns]
    GRITS_all(files, files_ns, args)


def cmd_tsr_hist(args, _cmd_args):
    plt.rcParams.update({"legend.fontsize": 15})
    params = {
        "linestyle": ["solid", "dotted", "dashdot"],
        "models": MODELS_RAW,
        "typePR": METRIC_DISPLAY,
        "typeIoU": ["@ 50 %", "E[0.5,1]"],
        "markers": ["o", "^", "D", "<", ">"],
        "dataset": {
            "brgm": "Table-BRGM",
            "pub": "PubTables",
            "arx": "Table-arXiv",
            "icdar": "ICDAR2013",
            "fin": "FinTabNet",
        },
    }
    generate_hist_tsr(args, params)


def cmd_conf(args, _cmd_args):
    files = [load_results(p) for p in args.files]
    conf_grid(files, args, MODELS_RAW)


def cmd_tradeoff2(args, _cmd_args):
    use_rc("tradeoff")
    tradeoff_plot(args)


def cmd_count(_args, _cmd_args):
    count_heatmaps()


def cmd_resume(_args, _cmd_args):
    df = data_frame(
        [
            "output_fig/benchmark_results_te_2.json",
            "output_fig/benchmark_results_te_3.json",
            "output_fig/benchmark_results_te_4.json",
        ]
    )
    df.to_csv("results2.csv")


COMMANDS = {
    "all": cmd_all,
    "expected": cmd_expected,
    "te-4": cmd_te4,
    "jaccard": cmd_jaccard,
    "generate_tsr_hist": cmd_generate_tsr_hist,
    "tsr_hist": cmd_tsr_hist,
    "conf": cmd_conf,
    "tradeoff2": cmd_tradeoff2,
    "count": cmd_count,
    "resume": cmd_resume,
}


# ---------------------------------------------------------------------------
# Stub kept for back-compat (formerly GRITS_all)
# ---------------------------------------------------------------------------


def GRITS_all(files, files_g, args):
    """Aggregate Topology / Content / TEDS for TP@0.5 predictions per model."""
    models = ["TATR", "XY", "VGT"]
    models_g = ["GROBID", "PdfPlumber", "Camelot", "PyMuPDF", "Docling", "LLM"]
    res: dict = {}

    def aggregate(file, score_col, gt_cols, names, idx):
        preds = np.array(
            sorted(
                np.array(
                    [
                        file["all"][k]
                        for k in (["score"] if score_col else []) + list(gt_cols)
                    ]
                ).T,
                key=lambda x: x[0],
                reverse=True,
            )
        )
        mask = preds[:, 0] >= 0.5
        sub = preds[mask]
        return [float(np.mean(np.abs(sub[:, c]))) for c in range(1, sub.shape[1])]

    for i, file in enumerate(files):
        res[models[i]] = aggregate(
            file, True, ["iou", "top", "con", "teds"], models, i
        )[1:]
    for i, file in enumerate(files_g):
        res[models_g[i]] = aggregate(
            file, False, ["iou", "top", "con", "teds"], models_g, i
        )[1:]
    save_json(res, args.save_dir + args.name + ".json")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    use_rc("default")
    cmd_args = vars(get_args())
    args = get_args()
    handler = COMMANDS.get(args.type)
    if handler is None:
        raise SystemExit(
            f"Unknown --type {args.type!r}; " f"expected one of {sorted(COMMANDS)}"
        )
    handler(args, cmd_args)


if __name__ == "__main__":
    main()
