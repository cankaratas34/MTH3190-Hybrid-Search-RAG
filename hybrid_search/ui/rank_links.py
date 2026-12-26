"""BM25 ve dense listelerinin hibrit listede nasıl birleştiğini gösteren çizim.

Üç liste yan yana durur; aynı doküman listeler arasında bir çizgiyle bağlanır.
"""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Sequence
from html import escape

from hybrid_search.ui.styles import BM25_COLOR, DENSE_COLOR, HYBRID_COLOR

_ROW_HEIGHT = 58  # styles.py'deki .row yüksekliğiyle aynı olmalı
_LINK_WIDTH = 72


def render_rank_links(
    bm25: Sequence[str],
    dense: Sequence[str],
    hybrid: Sequence[str],
    get_title: Callable[[str], str],
    rows: int = 10,
) -> str:
    """Sıralı doküman kimliklerinden karşılaştırma HTML'i üretir.

    bm25 ve dense tam listelerdir; ekranda ilk `rows` satırı görünür ama
    hibrit satırlarında yazan sıralar tam listeden hesaplanır.
    """
    bm25_ranks = {doc_id: rank for rank, doc_id in enumerate(bm25, start=1)}
    dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense, start=1)}

    def origin(doc_id: str) -> str:
        parts = [
            f"{name}: {ranks[doc_id]}. sıra" if doc_id in ranks else f"{name}: yok"
            for name, ranks in (("BM25", bm25_ranks), ("Dense", dense_ranks))
        ]
        return f'<div class="from">{", ".join(parts)}</div>'

    left, middle, right = bm25[:rows], hybrid[:rows], dense[:rows]
    return (
        '<div class="ranks-scroll"><div class="ranks">'
        + _column("BM25 (kelime)", BM25_COLOR, left, get_title)
        + _links(left, middle, BM25_COLOR)
        + _column("Hibrit", HYBRID_COLOR, middle, get_title, origin, "hybrid")
        + _links(middle, right, DENSE_COLOR)
        + _column("Dense (anlam)", DENSE_COLOR, right, get_title)
        + "</div></div>"
    )


def _column(
    heading: str,
    color: str,
    doc_ids: Sequence[str],
    get_title: Callable[[str], str],
    describe: Callable[[str], str] = lambda doc_id: "",
    css_class: str = "",
) -> str:
    rows = "".join(
        f'<div class="row" title="{escape(get_title(doc_id), quote=True)}">'
        f'<span class="number" style="color:{color}">{rank}</span>'
        f'<div><div class="title">{escape(get_title(doc_id))}</div>{describe(doc_id)}</div>'
        "</div>"
        for rank, doc_id in enumerate(doc_ids, start=1)
    )
    empty = "" if rows else "<p>Eşleşen doküman yok.</p>"
    return (
        f'<div class="{css_class}"><h4 style="color:{color}">{heading}</h4>{rows}{empty}</div>'
    )


def _links(left: Sequence[str], right: Sequence[str], color: str) -> str:
    """İki listede de bulunan dokümanları birleştiren eğriler."""
    right_positions = {doc_id: i for i, doc_id in enumerate(right)}
    height = _ROW_HEIGHT * max(len(left), len(right), 1)
    middle = _LINK_WIDTH / 2
    curves = []
    for i, doc_id in enumerate(left):
        if doc_id in right_positions:
            start = _ROW_HEIGHT * (i + 0.5)
            end = _ROW_HEIGHT * (right_positions[doc_id] + 0.5)
            curves.append(
                f'<path d="M0 {start} C{middle} {start} {middle} {end} {_LINK_WIDTH} {end}"/>'
            )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_LINK_WIDTH} {height}" '
        f'width="{_LINK_WIDTH}" height="{height}" fill="none" stroke="{color}" '
        f'stroke-width="2">{"".join(curves)}</svg>'
    )
    # Streamlit güvenlik için doğrudan yazılan <svg> etiketini siler; çizim bu
    # yüzden resim olarak gömülür. Görünmez başlık satır hizasını korur.
    image = b64encode(svg.encode()).decode()
    return (
        '<div><h4 style="visibility:hidden">.</h4>'
        f'<img alt="" src="data:image/svg+xml;base64,{image}"></div>'
    )
