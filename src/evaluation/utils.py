import os
from collections import Counter
import json
import statistics as stat
import torch
import numpy as np
from pymupdf import Rect
from nltk.util import ngrams  # function for making ngrams
import re
from bs4 import BeautifulSoup

NO_SCORE_MODELS = [
    "grobid",
    "llm",
    "plum",
    "cam",
    "pymu",
    "doc",
    "pedia",
    "gemini",
    "gpt",
    "qwen",
    "got",
    "monkey",
    "mathpix",
]

structure_class_names = [
    "table",
    "table column",
    "table row",
    "table column header",
    "table projected row header",
    "table spanning cell",
    "no object",
]
structure_class_map = {k: v for v, k in enumerate(structure_class_names)}
structure_class_thresholds = {
    "table": 0.5,
    "table column": 0.5,
    "table row": 0.5,
    "table column header": 0.5,
    "table projected row header": 0.5,
    "table spanning cell": 0.5,
    "no object": 10,
    # "table rotated": .5 # should not be there, for eval_custom
}
detection_class_thresholds = {
    "table": 0.05,  # 0.99 for better result, or 0.95
    "table rotated": 0.05,
    "no object": 10,
}


class RUN_FROM_PRED(object):
    def __init__(self, path):
        with open(path, "rb") as fp:
            self.prediction = json.load(fp)
        self.keys = self.prediction.keys()

    def __call__(self, data_loader):
        out = []
        for data in data_loader[1]:
            file = os.path.basename(data["img_path"])
            if file in self.keys:
                out.append(self.prediction[file])
            else:
                out.append({"boxes": [], "html": []})
        return out


def get_model(args, modelTD=None, modelTSR=None, postprocessors=None):
    name = args.model
    t = False if name in NO_SCORE_MODELS else True

    out = RUN_FROM_PRED(args.pred_dir + f"predictions_{name}.json")

    return out, t


# for output bounding box post-processing
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=1)


def tokenize_html(html_string: str | list, n: int = 2) -> list:
    if type(html_string) is list:
        try:
            html_string = html_string[0]
        except:
            print("here")
            return []
    try:
        tokenized = tokenize_html_gram(html_string)
        esBigrams = ngrams(tokenized, n)
        return list(esBigrams)
    except Exception as e:
        print(f"Error tokenizing HTML: {e}", html_string)
        return []


def ngram_score(gt: list[str], p: list[str]) -> float:
    counter1 = Counter(p)
    counter2 = Counter(gt)
    common_counts = {
        key: min(counter1[key], counter2[key])
        for key in counter1.keys() & counter2.keys()
    }
    all_counts = {
        key: max(counter1[key], counter2[key])
        for key in counter1.keys() | counter2.keys()
    }
    if sum(all_counts.values()) != 0:
        return sum(common_counts.values()) / sum(all_counts.values())
    else:
        return 0


# stop
def compute_fscore(num_true_positives, num_true, num_positives):
    """
    Compute the f-score or f-measure for a collection of predictions.

    Conventions:
    - precision is 1 when there are no predicted instances
    - recall is 1 when there are no true instances
    - fscore is 0 when recall or precision is 0
    """
    if num_positives > 0:
        precision = num_true_positives / num_positives
    else:
        precision = 1
    if num_true > 0:
        recall = num_true_positives / num_true
    else:
        recall = 1

    if precision + recall > 0:
        fscore = 2 * precision * recall / (precision + recall)
    else:
        fscore = 0

    return fscore, precision, recall


def compute_statistics(structures, cells):
    statistics = {}
    statistics["num_rows"] = len(structures["rows"])
    statistics["num_columns"] = len(structures["columns"])
    statistics["num_cells"] = len(cells)
    statistics["num_spanning_cells"] = len(
        [
            cell
            for cell in cells
            if len(cell["row_nums"]) > 1 or len(cell["column_nums"]) > 1
        ]
    )
    header_rows = set()
    for cell in cells:
        if cell["header"]:
            header_rows = header_rows.union(set(cell["row_nums"]))
    statistics["num_header_rows"] = len(header_rows)
    row_heights = [float(row["bbox"][3] - row["bbox"][1]) for row in structures["rows"]]
    if len(row_heights) >= 2:
        statistics["row_height_coefficient_of_variation"] = stat.stdev(
            row_heights
        ) / stat.mean(row_heights)
    else:
        statistics["row_height_coefficient_of_variation"] = 0
    column_widths = [
        float(column["bbox"][2] - column["bbox"][0]) for column in structures["columns"]
    ]
    if len(column_widths) >= 2:
        statistics["column_width_coefficient_of_variation"] = stat.stdev(
            column_widths
        ) / stat.mean(column_widths)
    else:
        statistics["column_width_coefficient_of_variation"] = 0

    return statistics


def iob(bbox1, bbox2):
    """
    Compute the intersection area over box area, for bbox1.
    """
    intersection = Rect(bbox1).intersect(bbox2)

    bbox1_area = Rect(bbox1).get_area()
    if bbox1_area > 0:
        return intersection.get_area() / bbox1_area

    return 0


def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b


def get_bbox_decorations(data_type, label):
    if label == 0:
        if data_type == "detection":
            return "brown", 0.05, 3, "//"
        else:
            return "brown", 0, 3, None
    elif label == 1:
        return "red", 0.15, 2, None
    elif label == 2:
        return "blue", 0.15, 2, None
    elif label == 3:
        return "magenta", 0.2, 3, "//"
    elif label == 4:
        return "cyan", 0.2, 4, "//"
    elif label == 5:
        return "green", 0.2, 4, "\\\\"

    return "gray", 0, 0, None


def compute_metrics_summary(sample_metrics, mode):
    """
    Print a formatted summary of the table structure recognition metrics
    averaged over all samples.
    """

    metrics_summary = {}

    metric_names = ["acc_con", "grits_top", "grits_con", "grits_loc"]
    if mode == "grits-all":
        metric_names += ["grits_rawloc", "dar_con_original", "dar_con"]

    simple_samples = [
        entry for entry in sample_metrics if entry["num_spanning_cells"] == 0
    ]
    metrics_summary["simple"] = {"num_tables": len(simple_samples)}
    if len(simple_samples) > 0:
        for metric_name in metric_names:
            metrics_summary["simple"][metric_name] = np.mean(
                [elem[metric_name] for elem in simple_samples]
            )

    complex_samples = [
        entry for entry in sample_metrics if entry["num_spanning_cells"] > 0
    ]
    metrics_summary["complex"] = {"num_tables": len(complex_samples)}
    if len(complex_samples) > 0:
        for metric_name in metric_names:
            metrics_summary["complex"][metric_name] = np.mean(
                [elem[metric_name] for elem in complex_samples]
            )

    metrics_summary["all"] = {"num_tables": len(sample_metrics)}
    if len(sample_metrics) > 0:
        for metric_name in metric_names:
            metrics_summary["all"][metric_name] = np.mean(
                [elem[metric_name] for elem in sample_metrics]
            )

    return metrics_summary


def print_metrics_line(name, metrics_dict, key, min_length=18):
    if len(name) < min_length:
        name = " " * (min_length - len(name)) + name
    try:
        print("{}: {:.4f}".format(name, metrics_dict[key]))
    except:
        print("{}: --".format(name))


def print_metrics_summary(metrics_summary, all=False):
    """
    Print a formatted summary of the table structure recognition metrics
    averaged over all samples.
    """

    print("-" * 100)
    for table_type in ["simple", "complex", "all"]:
        metrics = metrics_summary[table_type]
        print(
            "Results on {} tables ({} total):".format(table_type, metrics["num_tables"])
        )
        print_metrics_line("Accuracy_Con", metrics, "acc_con")
        print_metrics_line("GriTS_Top", metrics, "grits_top")
        print_metrics_line("GriTS_Con", metrics, "grits_con")
        print_metrics_line("GriTS_Loc", metrics, "grits_loc")
        if all:
            print_metrics_line("GriTS_RawLoc", metrics, "grits_rawloc")
            print_metrics_line("DAR_Con (original)", metrics, "dar_con_original")
            print_metrics_line("DAR_Con", metrics, "dar_con")
        print("-" * 50)


def div(x, y):
    return (x / y) if y != 0 else 0


def relu(x):
    return x * (x > 0)


# from TE_evaluator import normalize_cell, evaluate_TE_TEDS
# PRevent circular import


def normalize_cell_new(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["caption", "thead", "tbody", "th"]):
        if tag.name == "th":
            tag.name = "td"
        else:
            tag.decompose()

    for tag in soup.find_all(True):
        if tag.name not in ["table", "tr", "td"]:
            tag.unwrap()
        else:
            if tag.name == "td":
                new_attrs = {}
                for k, v in tag.attrs.items():
                    if k in ["rowspan", "colspan"]:
                        if str(v) != "1":
                            new_attrs[k] = v
                tag.attrs = new_attrs
            else:
                tag.attrs = {}

    return str(soup).replace("\n", "")


def normalize_cell(html: str) -> str:
    # TODO: remove attribute from tag (espacially table coords)
    # Warning, can have attribute
    if html is None:
        return ""
    html = re.sub(r"<caption>.*?</caption>", "", html, flags=re.DOTALL)
    html = re.sub(r"<thead", "<tr", html)
    html = re.sub(r"</thead>", "</tr>", html)
    html = re.sub(r"<th", "<td", html)
    html = re.sub(r"</th>", "</td>", html)
    html = re.sub(r"<tbody>", "", html)
    html = re.sub(r"</tbody>", "", html)
    html = re.sub(r"<table\b[^>]*>", "<table>", html)
    html_norm = re.sub(r"""\n""", "", html)
    return html_norm


def print_summary(file_name, metrics_Gri, metrics_TEDS):
    print(f"\n\n{file_name}\nGriTS TOPOLOGICAL & CONTENT")
    print("-" * 50)
    # print_metrics_line("GriTS_Top", metrics_Gri, 'grits_top')
    print_metrics_line("GriTS_Top_Norm", metrics_Gri, "grits_top_norm")
    # print_metrics_line("GriTS_Con", metrics_Gri, 'grits_con')
    print_metrics_line("GriTS_Con_Norm", metrics_Gri, "grits_con_norm")
    print("-" * 50)
    print("\n\nTEDS")
    print("-" * 50)
    # print_metrics_line("TEDS", metrics_TEDS, 'teds')
    print_metrics_line("TEDS_Norm", metrics_TEDS, "teds_norm")
    print("-" * 50)


def print_summary_mean(gri, teds):
    metrics_Gri, metrics_TEDS = {}, {}
    for metric_name in ["grits_top", "grits_con", "grits_top_norm", "grits_con_norm"]:
        metrics_Gri[metric_name] = np.mean([elem[metric_name] for elem in gri])
    for metric_name in ["teds", "teds_norm"]:
        metrics_TEDS[metric_name] = np.mean([elem[metric_name] for elem in teds])
    print_summary("OVERALL MEAN", metrics_Gri, metrics_TEDS)
    return metrics_Gri, metrics_TEDS


def ngram_score_wo_repition(gt, p):
    """Compute Jaccard index over n-gram on token."""
    matching = set(p) & set(gt)
    ensemble = set(p) | set(gt)
    return len(matching) / len(ensemble)


def tokenize_html_gram_wws(html_string: str, chara=2):
    """Tokenize, outputs list of string (2 charact). White space included."""
    html_string_norm = normalize_cell(html_string)
    tokens = re.findall(r"<[^>]+>|[^<]+", html_string_norm)
    processed_tokens = []
    for token in tokens:
        if not token.startswith("<") and not token.endswith(">"):
            # processed_tokens += token.strip().split()
            # token: 3 characters
            content = token.strip()
            processed_tokens += [
                content[i : i + chara] for i in range(0, len(content), chara)
            ]
    return processed_tokens


def tokenize_html_gram(html_string: str, chara=2):
    """Tokenize HTML content into character chunks (default 2), excluding whitespace."""
    html_string_norm = normalize_cell(html_string)
    tokens = re.findall(r"<[^>]+>|[^<]+", html_string_norm)
    processed_tokens = []
    for token in tokens:
        if not token.startswith("<") and not token.endswith(">"):
            # Remove all whitespace characters
            content = re.sub(r"\s+", "", token)
            processed_tokens += [
                content[i : i + chara]
                for i in range(0, len(content), chara)
                if content[i : i + chara]
            ]
    return processed_tokens


def xml_to_html(element, coords):
    """Remove namespace in the passed element tree."""
    for elem in element.iter():
        # Remove namespace in the tag name
        elem.tag = re.sub(r"\{.*\}", "", elem.tag)
        if elem.tag == "row":
            elem.tag = "tr"

        if elem.tag == "cell":
            elem.tag = "td"

        if "cols" in elem.attrib:
            elem.attrib["colspan"] = elem.attrib.pop("cols")

        if "rows" in elem.attrib:
            elem.attrib["rowspan"] = elem.attrib.pop("rows")

        if elem.tag == "table" and "coords" in elem.attrib and coords is not None:
            elem.attrib["coords"] = coords
    return element
