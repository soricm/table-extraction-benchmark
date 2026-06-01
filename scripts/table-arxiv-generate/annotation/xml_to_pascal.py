import xml.etree.ElementTree as ET
import os
import argparse


def create_output_xml(region_data, output_path, page_number):
    # Template structure for output XML
    annotation = ET.Element("annotation")

    filename = ET.SubElement(annotation, "filename")
    filename.text = f"page_{page_number}.jpg"

    path = ET.SubElement(annotation, "path")
    path.text = f"page_{page_number}.jpg"

    source = ET.SubElement(annotation, "source")
    database = ET.SubElement(source, "database")
    database.text = "PubTables1M-Structure"

    size = ET.SubElement(annotation, "size")
    width = ET.SubElement(size, "width")
    height = ET.SubElement(size, "height")
    depth = ET.SubElement(size, "depth")
    width.text = "639"  # Example values, change as needed
    height.text = "216"
    depth.text = "3"

    segmented = ET.SubElement(annotation, "segmented")
    segmented.text = "0"

    # Add objects (regions/cells)
    for cell in region_data:
        obj = ET.SubElement(annotation, "object")

        name = ET.SubElement(obj, "name")
        name.text = "table row"  # You can change this according to the type of region

        pose = ET.SubElement(obj, "pose")
        pose.text = "Frontal"

        truncated = ET.SubElement(obj, "truncated")
        truncated.text = "0"

        difficult = ET.SubElement(obj, "difficult")
        difficult.text = "0"

        occluded = ET.SubElement(obj, "occluded")
        occluded.text = "0"

        bndbox = ET.SubElement(obj, "bndbox")
        xmin = ET.SubElement(bndbox, "xmin")
        ymin = ET.SubElement(bndbox, "ymin")
        xmax = ET.SubElement(bndbox, "xmax")
        ymax = ET.SubElement(bndbox, "ymax")

        bbox = cell["bounding-box"]
        xmin.text = str(bbox["x1"])
        ymin.text = str(bbox["y1"])
        xmax.text = str(bbox["x2"])
        ymax.text = str(bbox["y2"])

        content = ET.SubElement(obj, "content")
        cont = cell["content"]
        content.text = str(cont)

    # Save to XML file
    tree = ET.ElementTree(annotation)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def extract_regions_and_generate_files(input_xml_path, output_dir):
    # Parse the input XML
    tree = ET.parse(input_xml_path)
    root = tree.getroot()

    # Find all <region> elements
    regions = root.findall(".//region")

    # Ensure the output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    name_file = os.path.basename(input_xml_path).replace(".xml", "")

    # Iterate over each region (which represents a page)
    for page_number, region in enumerate(regions, start=1):
        region_data = []

        # Extract cell details from the region
        cells = region.findall(".//cell")
        for cell in cells:
            bounding_box = cell.find("bounding-box")
            bbox = {
                "x1": float(bounding_box.attrib["x1"]),
                "y1": float(bounding_box.attrib["y1"]),
                "x2": float(bounding_box.attrib["x2"]),
                "y2": float(bounding_box.attrib["y2"]),
            }
            content = (
                cell.find("content").text if cell.find("content") is not None else ""
            )
            region_data.append({"bounding-box": bbox, "content": content})
        page_number = region.attrib["page"]

        output_file_path = os.path.join(
            output_dir, f"{name_file}-{int(page_number):02d}.xml"
        )
        create_output_xml(region_data, output_file_path, page_number)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--XML_dir", help="Directory for input XML")
    return parser.parse_args()


def main():
    args = get_args()
    print(args.__dict__)
    extract_regions_and_generate_files(args.XML_dir, output_dir="output/")


if __name__ == "__main__":
    main()
