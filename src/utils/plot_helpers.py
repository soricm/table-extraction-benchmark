from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
import matplotlib.legend_handler as mhandler
import typing as _t
from matplotlib.ticker import MultipleLocator
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Polygon
from adjustText import adjust_text
from matplotlib.patches import Circle
import matplotlib.lines as mlines


def plot_model_tradeoff(
    models: _t.List[str],
    sizes: _t.List[int],
    scores: _t.List[float],
    latencies: _t.List[float],
    colors: _t.List,
    logx: bool = False,
    size_scale: float = 600.0,
    figsize: _t.Tuple[float, float] = (10, 6),
    title: str = "",
    xlabel: str = "",
    # write latex style
    ylabel: str = "Scores (F1, AP)",
    save_path: _t.Optional[str] = None,
    labels_visible: bool = True,
    name_plot: str = "model",
) -> _t.Tuple[plt.Figure, plt.Axes]:
    """Scatter plot showing model latency (x) vs score (y) with marker size for model size.

    Args:
        models: list of model names (strings), same length as sizes/scores/latencies.
        sizes: list of numeric model sizes (e.g. number of params, MB). Used to set marker area.
        scores: list of numeric scores to plot on y axis.
        latencies: list of numeric latencies to plot on x axis.

    Keyword Args:
        logx: whether to use a logarithmic scale on the x axis (latency).
        size_scale: factor to scale normalized sizes into matplotlib marker areas.
        annotate: whether to annotate each point with its model name.
        annotate_size: if True annotate displayed size next to model name.
        annotate_latency: if True include latency in annotation.
        figsize: figure size tuple.
        cmap_name: matplotlib colormap name (used to color points distinctly).
        title, xlabel, ylabel: axis/title labels.
        save_path: optional path to save the figure (PNG/pdf). If None, figure is not saved.

    Returns:
        (fig, ax) matplotlib Figure and Axes objects so the caller can further customize or save.

    Example:
        fig, ax = plot_model_tradeoff(
            ["tatr","vgt"], [120.0, 40.0], [0.82, 0.75], [45.0, 10.0], logx=True
        )
    """
    # basic validation
    n = len(models)
    if not (len(sizes) == len(scores) == len(latencies) == n):
        raise ValueError(
            "models, sizes, scores and latencies must have the same length",
            len(sizes),
            len(scores),
            len(latencies),
        )

    # convert to numpy arrays
    order = sorted(range(len(sizes)), key=lambda i: sizes[i], reverse=True)
    sizes = [sizes[i] for i in order]
    scores = [scores[i] for i in order]
    latencies = [latencies[i] for i in order]
    models = [models[i] for i in order]
    colors = [colors[i] for i in order]

    sizes_a = np.asarray(sizes, dtype=int)
    scores_a = np.asarray(scores, dtype=float)
    lat_a = np.asarray(latencies, dtype=float)

    s_scaled = sizes_a
    fig, ax = plt.subplots(figsize=figsize)

    ax.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.25)
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle="-", linewidth=0.25, alpha=0.15)

    ax.scatter(lat_a, scores_a, s=s_scaled, c=colors, edgecolors="k")  # alpha=0.85,

    # Calculate and draw Pareto front (highest Y at each X)
    sorted_list = sorted(
        [[lat_a[i], scores_a[i]] for i in range(len(lat_a))], reverse=False
    )
    pareto_front = [sorted_list[0]]
    for pair in sorted_list[1:]:
        if pair[1] >= pareto_front[-1][1]:
            pareto_front.append(pair)

    pf_X = [pair[0] for pair in pareto_front]
    pf_Y = [pair[1] for pair in pareto_front]

    # Draw Pareto front with dotted line and keep handle for legend
    (pareto_line,) = ax.plot(
        pf_X,
        pf_Y,
        "-",
        color="red",
        linewidth=2.5,
        markersize=12,
        linestyle=":",
        zorder=0,
    )

    ax.set_xscale("log")

    if logx:
        # ax.set_xscale("log")
        ax.set(yscale="log", aspect="auto")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ylim = 0.9 if labels_visible else 1
    ax.set_ylim(0, ylim)
    # ax.set_xlim(0.001, 100)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    pos = {
        "Grobid": [0.002, 0.35],
        "PyMuPDF": [0.01 - 0.001 * 8, 0.1775],
        "PDFPlumber": [0.01 - 0.001 * 6, 0.075],
        "Camelot": [0.03, 0.145],
        "XY": [0.1 - 0.01 * 3, 0.5],
        "TATR": [0.35, 0.55],
        "Docling": [0.1 - 0.01 * 3, 0.7],
        "VGT": [0.275, 0.4],
        "GPT-4.1": [1, 0.08],
        "MonkeyOCR": [1 + 0.5, 0.675],
        "Mathpix": [5, 0.85],
        "Qwen2.5-VL": [1, 0.3],
        "Gemini 2.5 Pro": [10, 0.45],
        "TabPedia": [100 - 10 * 2, 0.325],
    }
    model_fake = ["XY", "TATR", "VGT", "TabPedia"]
    if labels_visible:
        texts = []
        for i, label in enumerate(models):
            dark_color = darken_hex(colors[i], factor=0.4)
            texts.append(
                ax.text(
                    pos[label][0],
                    pos[label][1],
                    label,
                    c=dark_color,
                    snap=True,
                    fontstyle="italic" if label in model_fake else "normal",
                )
            )

    # reference_areas = [5000, 3000, 1000, 100]
    reference_areas = [20 * 4**3 * 4, 20 * 4**3.5, 20 * 4**3, 40]
    for area in reference_areas:
        # Create a big circle
        bubbles = ax.scatter([], [], s=area)

    # Combine Pareto line handle with size handles
    all_handles = [
        Line2D(
            [0],
            [0],
            lw=2,
            linestyle=":",
            color="red",
            label="",
        ),
        bubbles,
    ]
    # all_labels = ["Pareto Front", "   # Param.    0, 100M, 1B, 1T"]
    all_labels = ["", ""]

    def set_marker_color(handle, orig_handle):
        handle.update_from(orig_handle)
        ring_colors = ["#1965B0", "#882E72", "#F7F056", "#4C8004"]

        handle.set_facecolor(ring_colors)
        handle.set_edgecolor("k")  # Keep edges black for contrast
        handle.set_linewidth(1.0)
        handle.set_alpha(0.25)  # Helpful if they overlap

    if labels_visible:
        legend = ax.legend(
            handles=all_handles,
            labels=all_labels,
            handlelength=2,
            # labelspacing=.,
            # handletextpad=0.5,
            scatterpoints=4,
            handler_map={
                type(bubbles): mhandler.HandlerPathCollection(
                    sizes=reference_areas,
                    marker_pad=1,
                    yoffsets=[0, -0.6, -1, -1.85],
                    update_func=set_marker_color,
                ),
            },
            frameon=False,
            bbox_to_anchor=(0.87, 0.975),
        )
        ax.text(100 - 45 - 5, 0.825, "Pareto Front", size=25)
        ax.text(100 - 45, 0.775, "# Param. (0,", size=25)
        ax.text(100 - 45, 0.7425, "100M, 1B, 1T)", size=25)
    # ax.text(100 - 10, 0.625, " 1B, 1T", size=25)
    plt.tight_layout()

    plt.savefig(
        f"{name_plot}.pdf",
        format="pdf",
        bbox_inches="tight",
    )
    plt.show()


def darken_hex(hex_color, factor=0.7):
    """Darken a hex color by multiplying RGB by factor."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0
    r *= factor
    g *= factor
    b *= factor
    return (r, g, b)
