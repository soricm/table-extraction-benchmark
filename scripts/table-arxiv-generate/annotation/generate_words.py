import xml.etree.ElementTree as ET
import json
import argparse
from tqdm import tqdm


def extract_pages_dimensions(file_path):
    json_file_path = file_path.replace(".xml", "_size.json")
    with open(json_file_path, "r", encoding="utf-8") as file:
        data_size = json.load(file)

    tree = ET.parse(file_path)
    root = tree.getroot()

    ns = {"alto": "http://www.loc.gov/standards/alto/ns-v3#"}

    pages = root.findall(".//alto:Page", ns)

    for page in tqdm(pages):

        result = []
        page_id = int(page.attrib.get("ID")[4:])  # Keep the number
        w = float(page.attrib.get("WIDTH"))
        h = float(page.attrib.get("HEIGHT"))

        W_IMG, H_IMG = data_size[page_id - 1].get("size")

        for text_block in page.findall(".//alto:TextLine", ns):

            for string in text_block.findall(".//alto:String", ns):
                hpos = float(string.attrib["HPOS"]) / w * W_IMG
                vpos = float(string.attrib["VPOS"]) / h * H_IMG
                width = float(string.attrib["WIDTH"]) / w * W_IMG
                height = float(string.attrib["HEIGHT"]) / h * H_IMG
                content = string.attrib["CONTENT"]

                bbox = [hpos, vpos, hpos + width, vpos + height]

                result.append({"bbox": bbox, "text": content})

        out_file = file_path.replace(".xml", f"_{page_id - 1}_words.json")
        with open(out_file, "w", encoding="utf-8") as json_file:
            json.dump(result, json_file, ensure_ascii=False, indent=4)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--XML_dir", help="Directory for input XML")
    return parser.parse_args()


def main():
    args = get_args()
    print(args.__dict__)
    extract_pages_dimensions(args.XML_dir)


if __name__ == "__main__":
    main()
