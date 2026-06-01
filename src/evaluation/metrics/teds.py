from table_recognition_metric import TEDS
from ..utils import normalize_cell


def add_html(html: str) -> str:
    return "<html><body>" + html + "</body></html>"


def evaluate_TE_TEDS(pred_html, true_html):
    teds = TEDS(structure_only=False)
    score = teds(add_html(true_html), add_html(pred_html))
    # score_s = teds_s(add_html(true_html), add_html(pred_html))
    pred_html_norm, true_html_norm = normalize_cell(pred_html), normalize_cell(
        true_html
    )

    score_norm = teds(add_html(true_html_norm), add_html(pred_html_norm))
    # score_norm_s = teds_s(add_html(true_html_norm), add_html(pred_html_norm))
    return {
        "teds": score,
        "teds_norm": score_norm,
      #  "teds_s": score_s,
      #  "teds_norm_s": score_norm_s,
    }
