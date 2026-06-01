import fitz, json
from collections import defaultdict
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from html import unescape, escape
from collections import defaultdict
import itertools
import argparse
import xml.etree.ElementTree as ET
import os
import argparse
from PIL import Image
from matplotlib import pyplot as plt
import matplotlib.patches as patches
import logging
import sys

# Setup logging
log_path = "/backup/marijan/loglog/annot.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout),  # Optional: keep printing to terminal
    ],
)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf")
    parser.add_argument("--html")
    parser.add_argument("--dir")
    parser.add_argument("--im")
    return parser.parse_args()


def read_pascal_voc(xml_file: str):

    tree = ET.parse(xml_file)
    root = tree.getroot()

    bboxes = []
    labels = []

    for object_ in root.iter("object"):

        ymin, xmin, ymax, xmax = None, None, None, None

        label = object_.find("name").text

        for box in object_.findall("bndbox"):
            ymin = float(box.find("ymin").text)
            xmin = float(box.find("xmin").text)
            ymax = float(box.find("ymax").text)
            xmax = float(box.find("xmax").text)

        bbox = [xmin, ymin, xmax, ymax]  # PASCAL VOC

        bboxes.append(bbox)
        labels.append(label)

    return bboxes, labels


class AnnotationGenerator:
    def __init__(
        self, file_pdf, file_latexml, folder_im, save_html=False, vizualize=False
    ):
        self.file_pdf = file_pdf
        self.file_latexml = file_latexml
        self.folder_im = folder_im
        self.save_html = save_html
        self.vizualize = vizualize

    def run(self):
        if not os.path.isfile(self.file_pdf) or not os.path.isfile(self.file_latexml):
            print("Missing file")
            return

        with open(self.file_latexml, "r", encoding="utf-8") as f:
            xml_data = f.read()
        if xml_data.startswith("FAIL_LATEXML"):
            print("FAIL_LATEXML")
            return

        with open(
            self.file_pdf.replace(".pdf", "_size.json"), "r", encoding="utf-8"
        ) as f:
            self.img_sizes = json.load(f)

        x = self.generate_ground_truth(xml_data)
        if x:
            if self.save_html:
                self.save_html_predictions(x)
            self.generate_annotation_files(x)
        return

    def build_page_dicts(self, links):
        x = {}
        if len(links) % 2 != 0:
            print("list has an odd number of elements")

        for i in range(0, len(links) - 1, 2):
            begin, end = links[i], links[i + 1]

            page = begin["page"] + 1
            if page != end["page"] + 1:
                logging.error(
                    f"{self.file_pdf} Begin and end table not on the same page: {page} {end['page'] + 1}"
                )
                return None
            tab = int(begin["nameddest"].split("-")[1])
            size_pt = begin["point_size"]
            rec_begin, rec_end = begin["from"], end["from"]
            bboxes = None
            if rec_begin.x1 < rec_end.x0:
                # left, right
                bboxes = [rec_begin.x1, rec_begin.y0, rec_end.x0, rec_end.y1]
            else:
                return None

            if bboxes:
                size_px = self.img_sizes[page - 1]["size"]
                bboxes_px = self.convert_to_pixel([bboxes], size_pt, size_px)
                x[begin["nameddest"]] = [page, bboxes_px[0]]
            else:
                return None
        return x

    def build_page_dicts_top_bot(self, links):
        x = {}
        if len(links) % 4 != 0:
            print("Warning")

        for i in range(0, len(links) - 1, 4):

            begin, t, b, end = [links[i + j] for j in range(4)]

            page = begin["page"] + 1
            if page != end["page"] + 1:
                logging.error(
                    f"{self.file_pdf} Begin and end table not on the same page: {page} {end['page'] + 1}"
                )
                return None

            # tab = int(begin['nameddest'].split('-')[1])
            size_pt = begin["point_size"]
            rec_begin, rec_t, rec_b, rec_end = (
                begin["from"],
                t["from"],
                b["from"],
                end["from"],
            )
            bboxes = None
            if rec_begin.x1 < rec_end.x0:
                print("left-right")
                # left, right
                bboxes = [rec_begin.x1, rec_begin.y0, rec_end.x0, rec_end.y1]
            if (rec_begin.x1 >= rec_end.x0) and (rec_begin.y1 < rec_end.y0):
                print("trop-bot")
                # top, bottom
                bboxes = [rec_t.x0, rec_t.y0, rec_b.x1, rec_b.y1]
            # else:
            #     print(page, rec_begin, rec_end)

            if bboxes:
                size_px = self.img_sizes[page - 1]["size"]
                bboxes_px = self.convert_to_pixel([bboxes], size_pt, size_px)
                x[begin["nameddest"]] = [page, bboxes_px[0]]
            else:
                return None
        return x

    def generate_ground_truth(self, xml_data):
        ref_links = self.extract_table_links()
        x = self.build_page_dicts(ref_links)  # build_page_dicts_top_bot
        if not x:
            return
        y = self.extract_html_tables(xml_data)

        print(x.keys())
        print(y.keys())
        if x.keys() == y.keys():
            for k in x.keys():
                coords = x[k][1]
                html = y[k]
                x[k].append(f"<table coords='{coords}'>" + html)
            return x
        else:
            return

    def extract_table_links(self):
        doc = fitz.open(self.file_pdf)
        links = []
        for page in doc:
            size = page.bound()
            for link in page.get_links():
                if link.get("nameddest", "").startswith("table-"):
                    link["point_size"] = [size.width, size.height]
                    links.append(link)
        return links

    def extract_html_tables(self, xml_data):
        soup = BeautifulSoup(xml_data, "html.parser")
        tables = {}
        for fig in soup.find_all("figure", class_="ltx_table"):
            anchor = fig.find("a", class_="ltx_anchor")
            table_id = anchor.get("id", "unknown-id") if anchor else "unknown-id"
            tabular = fig.find("span", class_="ltx_tabular")
            if not tabular:
                continue
            caption = fig.find("figcaption", class_="ltx_caption")
            tables[table_id] = self.tabular_to_html(tabular, caption)
        return tables

    def tabular_to_html(self, tabular, caption):
        cap = caption.get_text(strip=True)
        rows = [f"<caption>{escape(cap)}</caption>"]
        for tr in tabular.find_all("span", class_="ltx_tr"):
            cells = []
            for td in tr.find_all("span", class_="ltx_td", recursive=False):
                for note in td.find_all(class_="ltx_note"):
                    note.decompose()

                # math = td.find("math")
                # content = math.get("alttext", "") if math else td.get_text(strip=True)
                content = td.get_text(strip=True)

                attrs = "".join(
                    f' {k}="{v}"'
                    for k, v in td.attrs.items()
                    if k in {"rowspan", "colspan"}
                )
                cells.append(f"<td{attrs}>{escape(content)}</td>")  # unescape
            rows.append(f"<tr>{''.join(cells)}</tr>")
        return f"{''.join(rows)}</table>"

    def save_html_predictions(self, x):
        counter = defaultdict(int)
        for page, _, html in x.values():
            html_name = self.file_pdf.replace(".pdf", f"_{page-1}_{counter[page]}.html")
            with open(html_name, "w") as f:
                f.write(html)
            counter[page] += 1

    def generate_annotation_files(self, x):
        grouped = defaultdict(list)
        for page, coords, _ in x.values():
            grouped[page].append(coords)

        grouped = dict(grouped)
        for page, bboxes_px in grouped.items():
            size_px = self.img_sizes[page - 1]["size"]

            img_name = f"{os.path.basename(self.file_pdf).split('.')[0]}_{page-1}.jpg"
            output_xml = os.path.join(
                self.folder_im, f"{os.path.splitext(img_name)[0]}.xml"
            )
            im_filename = os.path.join(self.folder_im, img_name)
            self.write_xml(im_filename, size_px, bboxes_px, output_xml)
            if self.vizualize:
                save_dir_viz = output_xml[:-4] + "_viz.jpg"
                self.viz(output_xml, im_filename, save_dir_viz)

    def convert_to_pixel(self, boxes, pt_size, px_size):
        pw, ph = pt_size
        w, h = px_size
        return [
            [x1 / pw * w, y1 / ph * h, x2 / pw * w, y2 / ph * h]
            for x1, y1, x2, y2 in boxes
        ]

    def write_xml(self, filename, size, bboxes, output_path):
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = os.path.basename(filename)
        size_el = ET.SubElement(root, "size")
        ET.SubElement(size_el, "width").text = str(size[0])
        ET.SubElement(size_el, "height").text = str(size[1])
        ET.SubElement(size_el, "depth").text = "3"

        for box in bboxes:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = "table"
            bbox = ET.SubElement(obj, "bndbox")
            for name, val in zip(["xmin", "ymin", "xmax", "ymax"], box):
                ET.SubElement(bbox, name).text = str(int(val))

        ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)

    def viz(self, xml_filepath, img_filepath, save_dir_viz):
        bboxes, _ = read_pascal_voc(xml_filepath)
        img = Image.open(img_filepath)

        ax = plt.gca()
        ax.imshow(img, interpolation="lanczos")

        for bbox in bboxes:
            rect = patches.Rectangle(
                bbox[:2],
                bbox[2] - bbox[0],
                bbox[3] - bbox[1],
                linewidth=1,
                edgecolor="blue",
                facecolor="blue",
                alpha=0.5,
            )
            ax.add_patch(rect)
        plt.gcf().set_size_inches(20, 20)
        plt.axis("off")
        plt.savefig(save_dir_viz, bbox_inches="tight", dpi=50)
        plt.close(plt.gcf())


def main():
    args = parser()
    a = AnnotationGenerator(
        args.pdf, args.html, args.im, save_html=True, vizualize=True
    )
    a.run()


if __name__ == "__main__":
    main()
