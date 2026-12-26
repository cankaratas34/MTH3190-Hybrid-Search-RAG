"""Arayüzün renkleri ve stil kuralları.

Renkler anlam taşır: BM25 mavi, dense pembe, ikisinin birleşimi olan hibrit ise
bu iki rengin karışımı olan mordur. Tonlar, renk körlüğünde de ayırt
edilebilecek şekilde seçilmiştir; grafikler de aynı renkleri kullanır.
"""

BM25_COLOR = "#2F75CC"
DENSE_COLOR = "#C2356F"
HYBRID_COLOR = "#6232A0"

CSS = f"""
<style>
.block-container {{ max-width: 1120px; padding-top: 3rem; }}
.answer {{ font-size: 1.2rem; line-height: 1.65; max-width: 44rem; margin: .5rem 0 1rem; }}
.cite {{
  display: inline-block; min-width: 1.35em; padding: 0 .3em; margin-left: .15em;
  border-radius: 4px; background: {HYBRID_COLOR}; color: #fff;
  font-size: .8em; line-height: 1.5; text-align: center; font-weight: 600;
}}
.uncited {{ color: #8A4B00; font-size: .85em; }}
.source-title {{ font-weight: 600; font-size: 1.02rem; line-height: 1.4; }}
.source-meta {{ color: #566074; font-size: .9rem; margin: .1rem 0 .4rem; }}
.passage {{ max-width: 48rem; line-height: 1.55; margin: 0 0 .4rem; }}

.ranks {{
  display: grid; grid-template-columns: minmax(210px, 1fr) 72px minmax(230px, 1fr) 72px minmax(210px, 1fr);
  min-width: 820px;
}}
.ranks-scroll {{ overflow-x: auto; }}
.ranks h4 {{ margin: 0; padding: 0 0 .5rem; font-size: 1.05rem; }}
.ranks .row {{
  box-sizing: border-box; height: 58px; padding: 7px 10px; border-top: 1px solid #DCE0E8;
  display: grid; grid-template-columns: 1.7em 1fr; overflow: hidden;
}}
.ranks .number {{ font-weight: 700; }}
.ranks .title {{
  font-size: .87rem; line-height: 1.32; overflow: hidden;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
}}
.ranks .hybrid .title {{ -webkit-line-clamp: 1; }}
.ranks .from {{ font-size: .8rem; line-height: 1.4; color: #566074; }}
.ranks .hybrid .row {{ background: #F6F2FB; }}
.ranks img {{ display: block; max-width: none; }}
</style>
"""
