"""
inference_python_libraries.py

This script run inference for python libraries (Camelot, PDFPlumber) on a specified dataset.

Usage:
    python inference_python_libraries.py --model model_name --dataset dataset_name --folder_pdf /path/to/pdf/ --list_pdf list_pdf_files.txt --folder_im /path/to/images/ --save_dir /path/to/save/predictions/
"""

import pymupdf
import camelot
import pdfplumber
import numpy as np
import argparse
import os
import json
import torch
from tqdm import tqdm
from PIL import Image
import logging
from collections import defaultdict
from pathlib import Path
from docling.document_converter import DocumentConverter

# from ..utils import save_json

logging.getLogger("pdfminer").setLevel(logging.ERROR)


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
        return super(NpEncoder, self).default(obj)


def save_json(dico, path):
    with open(path, "w") as file:
        json.dump(dico, file, cls=NpEncoder)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["plum", "cam", "pymu", "doc"])
    parser.add_argument("--folder_pdf")
    parser.add_argument("--list_pdf")
    parser.add_argument("--folder_im")
    parser.add_argument("--save_dir")
    parser.add_argument("--dataset")
    parser.add_argument("--recent_checkpoint")
    return parser.parse_args()


def get(pos, x):
    if not x:
        return
    else:
        if pos == "t":
            return x.t
        if pos == "b":
            return x.b
        if pos == "r":
            return x.r
        if pos == "l":
            return x.l


def filter(arr):
    return [x for x in arr if x is not None]


class PythonLib(object):
    def __init__(self, args):
        self.model = args.model
        self.dataset = args.dataset
        self.folder_pdf = args.folder_pdf
        self.folder_im = args.folder_im
        self.save_dir = args.save_dir
        # with open(args.recent_checkpoint, "r") as fp:
        #     recent_checkpoint = json.load(fp)
        # self.done = list(recent_checkpoint.keys())
        # self.done = set([image.split('_')[0] for image in self.done])

    def run_pred(self, pdf_files):
        predictions = {}
        for i, pdf_file in tqdm(enumerate(pdf_files)):
            # if pdf_file.split('.')[0] in self.done:
            #     continue
            # print(pdf_file)
            filename = self.folder_pdf + pdf_file
            pred = self.generate_json_pred(filename)
            # print(pred)
            predictions = predictions | pred
            # if i % 100 == 0:
            #   save_json(predictions, self.save_dir + f"{i}_predictions_{self.model}.json")
        save_json(predictions, self.save_dir + f"predictions_{self.model}.json")

    def convert_bbox_to_pixels(
        self, bbox, pdf_width_pt, pdf_height_pt, img_width_px, img_height_px
    ):
        x0_pt, y0_pt, x1_pt, y1_pt = bbox

        x0_px = x0_pt * (img_width_px / pdf_width_pt)
        x1_px = x1_pt * (img_width_px / pdf_width_pt)
        y0_px = y0_pt * (img_height_px / pdf_height_pt)
        y1_px = y1_pt * (img_height_px / pdf_height_pt)

        if self.model == "cam":
            return [x0_px, img_height_px - y1_px, x1_px, img_height_px - y0_px]

        if self.model in ["plum", "pymu", "doc"]:
            return [x0_px, y0_px, x1_px, y1_px]

    def list_to_html_table(self, data):
        html = ["<table>"]
        for row in data:
            html.append("<tr>")
            for cell in row:
                # cell_html = cell.replace('\n', '<br>')
                html.append(f"<td>{cell}</td>")
            html.append("</tr>")
        html.append("</table>")
        return ["".join(html)]

    def generate_json_pred(self, filename):
        if self.model == "cam":
            return self.generate_json_pred_camelot(filename)
        if self.model == "plum":
            return self.generate_json_pred_plum(filename)
        if self.model == "pymu":
            return self.generate_json_pred_pymu(filename)
        if self.model == "doc":
            return self.generate_json_pred_doc(filename)

    def get_id(self, name, page_num):
        if self.dataset == "brgm":
            return f"{name}-{page_num:02d}.jpg"
        if self.dataset in ["pub", "arx"]:
            return f"{name}_{page_num-1}.jpg"

    def generate_json_pred_doc(self, filename):
        predictions = defaultdict(lambda: defaultdict(list))
        name = os.path.basename(filename).split(".")[0]
        folder_im = self.folder_im

        try:
            input_doc_path = Path(filename)
            doc_converter = DocumentConverter()
            conv_res = doc_converter.convert(input_doc_path)
            page_size = conv_res.document.pages
            # print("len=",len(conv_res.document.tables))
        except:
            return predictions

        if self.dataset == "pub":
            pages_number = [
                int(f.split("_")[1].split(".")[0]) + 1
                for f in os.listdir(folder_im)
                if f.startswith(name) and os.path.isfile(os.path.join(folder_im, f))
            ]
            # print(pages_number)

        for table in conv_res.document.tables:
            page_num = table.prov[0].page_no  # start at 1
            # print(page_num)
            if self.dataset == "pub":
                if not (page_num in pages_number):
                    continue

            id_img = self.get_id(name, page_num)
            file_path_im = os.path.join(self.folder_im, id_img)
            try:
                im = Image.open(file_path_im)
                W_IMG, H_IMG = im.size
            except:
                print("no image")
                continue
            try:
                left = [get("l", cell[0].bbox) for cell in table.data.grid]
                top = [get("t", cell.bbox) for cell in table.data.grid[0]]
                right = [get("r", cell[-1].bbox) for cell in table.data.grid]
                bottom = [get("b", cell.bbox) for cell in table.data.grid[-1]]

                left = np.min(filter(left))
                top = np.min(filter(top))
                right = np.max(filter(right))
                bottom = np.max(filter(bottom))
                tab_bbox = [left, top, right, bottom]

                coords = self.convert_bbox_to_pixels(
                    tab_bbox,
                    page_size[page_num].size.width,
                    page_size[page_num].size.height,
                    W_IMG,
                    H_IMG,
                )
                # print(id_img, coords)
                predictions[id_img]["boxes"].append(coords)
                predictions[id_img]["html"].append(table.export_to_html())
                # print(table.prov)
                # print(table.prov[0].bbox)
            except:
                continue

        return predictions

    def generate_json_pred_pymu(self, filename):
        predictions = defaultdict(lambda: defaultdict(list))
        name = os.path.basename(filename).split(".")[0]
        folder_im = self.folder_im

        if self.dataset == "pub":
            pages_number = [
                int(f.split("_")[1].split(".")[0]) + 1
                for f in os.listdir(folder_im)
                if f.startswith(name) and os.path.isfile(os.path.join(folder_im, f))
            ]
        doc = pymupdf.open(filename)  # open document
        for page in doc:
            if self.dataset == "pub":
                if not (page.number + 1 in pages_number):
                    continue

            tabs = page.find_tables()

            try:
                if tabs.tables:
                    for tab in tabs:
                        page_num = page.number + 1
                        id_img = self.get_id(name, page_num)
                        file_path_im = os.path.join(self.folder_im, id_img)
                        try:
                            im = Image.open(file_path_im)
                            W_IMG, H_IMG = im.size
                        except:
                            print("no image")
                            continue
                        coords = self.convert_bbox_to_pixels(
                            tab.bbox,
                            page.mediabox_size.x,
                            page.mediabox_size.y,
                            W_IMG,
                            H_IMG,
                        )
                        # print(id_img)
                        predictions[id_img]["boxes"].append(coords)
                        predictions[id_img]["html"].append(
                            self.list_to_html_table(tab.extract())
                        )
            except:
                continue
        return predictions

    def generate_json_pred_plum(self, filename):
        predictions = {}
        name = os.path.basename(filename).split(".")[0]
        try:
            with pdfplumber.open(filename) as pdf:
                for i in range(len(pdf.pages)):
                    page = pdf.pages[i]
                    tables = page.find_tables()
                    if tables:

                        pred = {"boxes": [], "html": []}
                        for table in tables:
                            page_num = table.page.page_number

                            id_img = self.get_id(name, page_num)

                            file_path_im = os.path.join(self.folder_im, id_img)
                            try:
                                im = Image.open(file_path_im)
                                W_IMG, H_IMG = im.size
                            except:
                                print("no image")
                                continue
                            coords = self.convert_bbox_to_pixels(
                                table.bbox,
                                table.page.width,
                                table.page.height,
                                W_IMG,
                                H_IMG,
                            )
                            pred["boxes"].append(coords)
                            pred["html"].append(
                                self.list_to_html_table(table.extract())
                            )
                            predictions[id_img] = pred
        except:
            return predictions
        return predictions

    def generate_json_pred_camelot(self, filename):
        name = os.path.basename(filename).split(".")[0]

        folder_im = self.folder_im
        predictions = defaultdict(lambda: defaultdict(list))

        if self.dataset == "pub":
            pages_number = [
                str(int(f.split("_")[1].split(".")[0]) + 1)
                for f in os.listdir(folder_im)
                if f.startswith(name) and os.path.isfile(os.path.join(folder_im, f))
            ]
            pages_tables = ",".join(pages_number)
        else:
            pages_tables = "all"

        try:
            tables = camelot.read_pdf(filename, flavor="lattice", pages=pages_tables)
            with pdfplumber.open(filename) as pdf:
                for table in tables:
                    if not table.df.map(lambda x: str(x).strip() == "").all().all():
                        page_number = int(table.page) - 1  # Camelot is 1-based
                        page = pdf.pages[page_number]

                        page_num = table.page

                        id_img = self.get_id(name, page_num)

                        file_path_im = os.path.join(folder_im, id_img)
                        try:
                            im = Image.open(file_path_im)
                            W_IMG, H_IMG = im.size
                        except:
                            continue
                        coords = self.convert_bbox_to_pixels(
                            table._bbox, page.width, page.height, W_IMG, H_IMG
                        )
                        table.df = table.df.map(
                            lambda x: x.replace("\t", " ") if isinstance(x, str) else x
                        )
                        table.df = table.df.map(
                            lambda x: x.replace("\n", "") if isinstance(x, str) else x
                        )
                        html = table.df.to_html(index=False, header=False).replace(
                            "\n", ""
                        )
                        predictions[id_img]["boxes"].append(coords)
                        predictions[id_img]["html"].append("".join(html.splitlines()))
                    else:
                        continue
        except:
            return predictions
        return predictions


def main():
    args = parser()
    if args.list_pdf:
        with open(args.list_pdf, "r", encoding="utf-8") as f:
            # pdf_files = [line.strip() for line in f for line in islice(f, 20100 - 1, None)]
            pdf_files = [line.strip() for line in f]
    else:
        pdf_files = []
        for filename in os.listdir(args.folder_pdf):
            if filename.endswith(".pdf"):
                pdf_files.append(filename)

    pythonlib = PythonLib(args)
    pythonlib.run_pred(pdf_files)


if __name__ == "__main__":
    main()
