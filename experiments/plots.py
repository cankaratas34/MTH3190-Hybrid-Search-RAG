"""Deney sonuçlarının grafikleri (docs/figures/*.png)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from experiments.studies import BM25, DENSE, HYBRID, RERANKED, WEIGHTED
from hybrid_search.config import ROOT_DIR
from hybrid_search.ui.styles import BM25_COLOR, DENSE_COLOR, HYBRID_COLOR

FIGURES_DIR = ROOT_DIR / "docs" / "figures"

_COLORS = {
    BM25: BM25_COLOR, DENSE: DENSE_COLOR,
    HYBRID: HYBRID_COLOR, WEIGHTED: HYBRID_COLOR, RERANKED: HYBRID_COLOR,
}
_INK, _MUTED, _GRID = "#1C2433", "#566074", "#E3E6EC"


def draw_all(results: Mapping, directory: Path = FIGURES_DIR) -> None:
    """Bütün grafikleri çizer."""
    directory.mkdir(parents=True, exist_ok=True)
    figures = {
        "yontem_karsilastirma": _method_comparison(results["comparison"]),
        "sorgu_turleri": _query_types(results["overlap"], results["synonyms"]),
        "yeniden_siralama": _reranking(results["reranking"]),
        "parametreler": _parameters(results["tuning"]),
    }
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.png", dpi=200, facecolor="white")


def _method_comparison(comparison: Mapping) -> Figure:
    figure = Figure(figsize=(7.2, 2.9), layout="constrained")
    axes = figure.subplots()
    methods = comparison["methods"]
    rows = range(len(methods), 0, -1)
    for row, (name, scores) in zip(rows, methods.items(), strict=True):
        low, high = scores["ndcg_interval"]
        axes.plot((low, high), (row, row), color=_COLORS[name], linewidth=2, alpha=0.45)
        axes.plot(scores["NDCG@10"], row, "o", color=_COLORS[name], markersize=9)
        axes.annotate(
            f"{scores['NDCG@10']:.3f}", (scores["NDCG@10"], row), (0, 8),
            textcoords="offset points", ha="center", color=_INK, fontsize=9.5,
        )
    axes.set_yticks(list(rows), list(methods))
    axes.set_ylim(0.5, len(methods) + 0.75)
    _style(axes, grid_axis="x")
    axes.set_xlabel(f"NDCG@10 ({comparison['query_count']} test sorgusu, çizgi: %95 güven aralığı)")
    return figure


def _query_types(overlap: Sequence[Mapping], synonyms: Mapping) -> Figure:
    figure = Figure(figsize=(7.2, 3.4), layout="constrained")
    left, right = figure.subplots(1, 2, sharey=True, width_ratios=(3, 2))

    names = (BM25, DENSE, HYBRID)
    _lines(left, {name: [group["ndcg"][name] for group in overlap] for name in names}, connect=False)
    left.set_xticks(
        range(len(overlap)),
        [f"{group['group']}\n{group['query_count']} sorgu" for group in overlap],
    )
    left.set_title("Doğru dokümanla kelime örtüşmesi")

    methods = synonyms["methods"]
    _lines(right, {
        name: [methods[name]["original"], methods[name]["synonym"]] for name in names
    })
    # Dense etiketi yukarı, hibrit etiketi aşağı kayar; değerleri çok yakındır.
    for name, offset in zip(names, (0, 5, -5), strict=True):
        right.annotate(
            f"{methods[name]['synonym']:.3f}", (1, methods[name]["synonym"]), (10, offset),
            textcoords="offset points", va="center", color=_INK, fontsize=9,
        )
    right.set_xticks((0, 1), ("Özgün\nsorgu", "Eş anlamlı\nkelimelerle"))
    right.set_title(f"Eş anlamlı kelimeler ({synonyms['query_count']} sorgu)")
    right.set_xlim(-0.3, 1.45)

    for axes in (left, right):
        _style(axes, grid_axis="y")
    left.set_ylabel("NDCG@10")
    figure.legend(
        *left.get_legend_handles_labels(), loc="outside upper left", ncols=3,
        frameon=False, labelcolor=_INK,
    )
    return figure


def _reranking(reranking: Mapping) -> Figure:
    figure = Figure(figsize=(6.2, 3.1), layout="constrained")
    axes = figure.subplots()
    stages = reranking["first_stages"]
    _lines(axes, {name: [stage["before"], *stage["after"]] for name, stage in stages.items()})
    labels = ["Yok", *(str(depth) for depth in reranking["depths"])]
    axes.set_xticks(range(len(labels)), labels)
    axes.set_xlabel("Cross-encoder'ın yeniden sıraladığı aday sayısı")
    axes.set_ylabel("NDCG@10")
    _style(axes, grid_axis="y")
    figure.legend(
        *axes.get_legend_handles_labels(), loc="outside upper left", ncols=2,
        frameon=False, title="İlk aşama", labelcolor=_INK, alignment="left",
    )
    return figure


def _parameters(tuning: Mapping) -> Figure:
    figure = Figure(figsize=(9.4, 3.1), layout="constrained")
    heat, rrf, weight = figure.subplots(1, 3, width_ratios=(1.25, 1, 1))

    grid, k1_values, b_values = (tuning["bm25"][key] for key in ("ndcg", "k1", "b"))
    ramp = LinearSegmentedColormap.from_list("mavi", ("#EAF2FC", BM25_COLOR, "#123A6B"))
    heat.imshow(grid, cmap=ramp, aspect="auto")
    low, high = min(map(min, grid)), max(map(max, grid))
    for row, values in enumerate(grid):
        for column, value in enumerate(values):
            dark = (value - low) / (high - low) > 0.45
            heat.text(
                column, row, f"{value:.3f}", ha="center", va="center",
                fontsize=8, color="white" if dark else _INK,
            )
    heat.set_xticks(range(len(b_values)), b_values)
    heat.set_yticks(range(len(k1_values)), k1_values)
    heat.set(xlabel="b (uzunluk cezası)", ylabel="k1 (tf doygunluğu)")
    heat.set_title("BM25")
    _style(heat, grid_axis=None)

    _curve(rrf, tuning["rrf"]["k"], tuning["rrf"]["ndcg"], "k", "RRF")
    _curve(
        weight, tuning["weighted"]["dense_weight"], tuning["weighted"]["ndcg"],
        "Dense ağırlığı", "Ağırlıklı birleştirme",
    )
    return figure


def _curve(axes: Axes, x: Sequence, y: Sequence[float], label: str, title: str) -> None:
    """En iyi noktası işaretli tek çizgi."""
    axes.plot(x, y, color=HYBRID_COLOR, linewidth=2)
    best = max(range(len(y)), key=lambda i: y[i])
    axes.plot(x[best], y[best], "o", color=HYBRID_COLOR, markersize=8)
    axes.annotate(
        f"{y[best]:.3f}", (x[best], y[best]), (6, 7), textcoords="offset points",
        ha="left", color=_INK, fontsize=9,
    )
    axes.margins(y=0.18)
    axes.set(xlabel=label, ylabel="NDCG@10")
    axes.set_title(title)
    _style(axes, grid_axis="y")


def _lines(axes: Axes, series: Mapping[str, Sequence[float]], connect: bool = True) -> None:
    """Her yönteme bir çizgi; connect=False ise yan yana noktalar."""
    for position, (name, values) in enumerate(series.items()):
        shift = 0.0 if connect else 0.16 * (position - (len(series) - 1) / 2)
        axes.plot(
            [i + shift for i in range(len(values))], values, color=_COLORS[name],
            linewidth=2 if connect else 0, marker="o", markersize=8 if connect else 10,
            markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3,
        )


def _style(axes: Axes, grid_axis: str | None) -> None:
    """Çerçeve ve ızgara geri planda kalır; öne çıkan veri olur."""
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.tick_params(length=0, colors=_MUTED, labelsize=9)
    axes.xaxis.label.set(color=_MUTED, fontsize=9.5)
    axes.yaxis.label.set(color=_MUTED, fontsize=9.5)
    axes.title.set(color=_INK, fontsize=10.5)
    if grid_axis:
        axes.grid(axis=grid_axis, color=_GRID, linewidth=0.8)
        axes.set_axisbelow(True)
