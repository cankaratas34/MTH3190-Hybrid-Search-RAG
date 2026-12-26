"""Web arayüzü. Açmak için: python main.py app"""

from __future__ import annotations

import json
from html import escape

import streamlit as st

from hybrid_search.config import RESULTS_DIR, ROOT_DIR
from hybrid_search.dataset import SciFactLoader
from hybrid_search.engine import SearchEngine
from hybrid_search.errors import HybridSearchError
from hybrid_search.rag.context import Source
from hybrid_search.rag.pipeline import Answer
from hybrid_search.ui.rank_links import render_rank_links
from hybrid_search.ui.styles import CSS

EXAMPLE_QUESTIONS = (
    "Do sugar-sweetened drinks increase the risk of type 2 diabetes?",
    "Does aspirin reduce the risk of colorectal cancer?",
    "Do statins lower cholesterol?",
)
EXAMPLE_QUERIES = (
    "does eating less sugar protect the heart",
    "heart attack prevention",
    "p16INK4A aging",
)
FIGURES = (
    ("yontem_karsilastirma", "Yöntemlerin genel başarımı"),
    ("sorgu_turleri", "Kelimeler tutmadığında ne oluyor?"),
    ("yeniden_siralama", "Cross-encoder'ın katkısı"),
    ("parametreler", "Parametre taraması (train sorguları)"),
)


@st.cache_resource(show_spinner="Arama motoru hazırlanıyor. İlk açılışta birkaç dakika sürebilir.")
def load_engine() -> SearchEngine:
    """Modeller bir kez yüklenir, sayfa yenilense de bellekte kalır."""
    engine = SearchEngine(SciFactLoader().load_documents())
    engine.hybrid.search("warm up", top_k=1)
    return engine


def main() -> None:
    st.set_page_config(page_title="Hibrit arama", page_icon="🔎", layout="wide")
    st.html(CSS)
    st.title("Hibrit arama")
    st.write(
        "5.183 bilimsel makale özetinde hem kelimeye hem anlama göre arar, "
        "bulduklarından kaynak göstererek cevap yazar."
    )
    try:
        engine = load_engine()
        ask_tab, compare_tab, results_tab = st.tabs(
            ["Soru sor", "Yöntemleri karşılaştır", "Başarım"]
        )
        with ask_tab:
            show_question_page(engine)
        with compare_tab:
            show_comparison_page(engine)
        with results_tab:
            show_results_page()
    except HybridSearchError as exc:
        st.error(str(exc))


# --- Soru sor ------------------------------------------------------------------


def show_question_page(engine: SearchEngine) -> None:
    question = _query_form("ask", "Sorun (İngilizce)", "Cevapla", EXAMPLE_QUESTIONS)
    if not question:
        return

    # Sekme değişince cevap baştan üretilmesin diye son cevap saklanır.
    answer = st.session_state.get("answer")
    if answer is None or answer.question != question:
        answer = _generate_answer(engine, question)
        st.session_state["answer"] = answer
    _show_answer(answer)


def _generate_answer(engine: SearchEngine, question: str) -> Answer:
    placeholder = st.empty()
    with placeholder.container():
        with st.spinner("İlgili özetler aranıyor..."):
            sources = engine.rag.retrieve(question)
        with st.spinner("Cevap yazılıyor. İşlemcide 10-30 saniye sürer."):
            text = st.write_stream(engine.rag.stream(question, sources)) if sources else ""
            answer = engine.rag.finish(question, str(text), sources)
    placeholder.empty()
    return answer


def _show_answer(answer: Answer) -> None:
    if not answer.sources:
        st.info(
            "Bu soru koleksiyonun konusu dışında görünüyor. Koleksiyon tıp ve "
            "biyoloji makalelerinden oluşuyor; bu alanda bir soru dene."
        )
        return

    if answer.is_answered:
        st.html(f'<p class="answer">{" ".join(map(_sentence_html, answer.sentences))}</p>')
        st.caption(
            "Cevabı küçük bir dil modeli yazdı, hata yapabilir. Kaynaktan kontrol et; "
            "tıbbi tavsiye değildir."
        )
    else:
        st.info("Bulunan özetler bu soruyu cevaplamıyor. En yakın dokümanlar aşağıda.")

    cited = [s for s in answer.sources if s.number in answer.cited_numbers]
    others = [s for s in answer.sources if s.number not in answer.cited_numbers]
    if cited:
        st.subheader("Kaynaklar")
        for source in cited:
            _show_source(source)
    if others:
        st.subheader("Bulunan ama cevapta kullanılmayanlar" if cited else "En yakın dokümanlar")
        for source in others:
            _show_source(source)


def _sentence_html(sentence) -> str:
    if sentence.citations:
        marks = "".join(f'<span class="cite">{number}</span>' for number in sentence.citations)
    else:
        marks = '<span class="uncited">(kaynakla eşleşmedi)</span>'
    return f"{escape(sentence.text)} {marks}"


def _show_source(source: Source) -> None:
    document = source.document
    st.html(
        f'<div class="source-title"><span class="cite">{source.number}</span> '
        f"{escape(document.title)}</div>"
        f'<div class="source-meta">Doküman {escape(document.doc_id)}</div>'
        + "".join(f'<p class="passage">{escape(passage)}</p>' for passage in source.passages)
    )
    with st.expander("Özetin tamamı"):
        st.text(document.text)


# --- Yöntemleri karşılaştır ------------------------------------------------------


def show_comparison_page(engine: SearchEngine) -> None:
    query = _query_form("compare", "Arama sorgusu (İngilizce)", "Karşılaştır", EXAMPLE_QUERIES)
    if not query:
        return

    sources = {
        name: [result.doc_id for result in results]
        for name, results in engine.hybrid.search_sources(query).items()
    }
    hybrid = [result.doc_id for result in engine.hybrid.search(query, top_k=10)]
    st.write(
        "Ortadaki liste, iki yandaki listenin birleşimi. Çizgiler aynı dokümanı bağlıyor: "
        "iki taraftan da çizgi alan doküman üst sıralara çıkıyor."
    )
    st.html(
        render_rank_links(
            sources["BM25"], sources["Dense"], hybrid,
            get_title=lambda doc_id: engine.document(doc_id).title,
        )
    )


# --- Başarım ------------------------------------------------------------------


def show_results_page() -> None:
    """Deney sonuçlarını dosyadan okur; burada hesaplama yapılmaz."""
    path = RESULTS_DIR / "experiments.json"
    if not path.is_file():
        st.info("Henüz deney sonucu yok. Üretmek için: python main.py experiments")
        return

    comparison = json.loads(path.read_text(encoding="utf-8"))["comparison"]
    st.write(
        f"{comparison['query_count']} test sorgusunda, alakalılık etiketleri hazır "
        "SciFact koleksiyonuyla ölçüldü. Değerler 0 ile 1 arasında, yüksek olan daha iyi."
    )
    st.table(
        [
            {"Yöntem": name}
            | {
                metric: f"{value:.4f}"
                for metric, value in scores.items()
                if metric != "ndcg_interval"
            }
            for name, scores in comparison["methods"].items()
        ]
    )
    for name, heading in FIGURES:
        figure = ROOT_DIR / "docs" / "figures" / f"{name}.png"
        if figure.is_file():
            st.subheader(heading)
            st.image(str(figure), width="content" if name == "yeniden_siralama" else "stretch")


# --- Ortak ---------------------------------------------------------------------


def _query_form(key: str, label: str, button: str, examples: tuple[str, ...]) -> str:
    """Metin kutusu ve örnekler; gönderilen son metni döner."""

    def submit_example() -> None:
        if st.session_state[f"{key}_example"]:
            st.session_state[f"{key}_input"] = st.session_state[f"{key}_example"]
            st.session_state[f"{key}_query"] = st.session_state[f"{key}_example"]

    def submit_text() -> None:
        st.session_state[f"{key}_query"] = st.session_state[f"{key}_input"].strip()

    with st.form(f"{key}_form", border=False):
        box, action = st.columns([5, 1], vertical_alignment="bottom")
        box.text_input(label, key=f"{key}_input")
        action.form_submit_button(button, type="primary", on_click=submit_text, width="stretch")
    st.pills("Örnekler", examples, key=f"{key}_example", on_change=submit_example)
    return st.session_state.get(f"{key}_query", "")


main()
