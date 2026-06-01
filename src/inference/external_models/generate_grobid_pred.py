"""
Generate table predictions from GROBID TEI XML output.

This script processes GROBID's TEI XML output to extract table information and convert
it into a standardized JSON format for table detection and structure analysis.

Example usage:
    python generate_grobid_pred.py --XML_dir path/to/xml --save_dir path/to/output \
        --dataset brgm --im path/to/images
"""

import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm
import os
import argparse
from PIL import Image
import re
from datetime import datetime
import time
import psutil
import csv

# Constants
NAMESPACE = {"tei": "http://www.tei-c.org/ns/1.0"}
TEI_XML_SUFFIX = ".tei.xml"


def get_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        argparse.Namespace: Parsed command line arguments with:
            - XML_dir: Directory containing input TEI XML files
            - save_dir: Directory to save prediction outputs
            - dataset: Dataset name (e.g., 'brgm', 'pub', 'arx')
            - im: Directory containing page images
    """
    parser = argparse.ArgumentParser(
        description="Process GROBID TEI XML output for table detection"
    )
    parser.add_argument(
        "--XML_dir", required=True, help="Directory containing input TEI XML files"
    )
    parser.add_argument(
        "--save_dir", required=True, help="Directory to save prediction outputs"
    )
    parser.add_argument("--dataset", required=True, help="Dataset name (e.g., brgm)")
    parser.add_argument("--im", required=True, help="Directory containing page images")
    return parser.parse_args()


def safe_divide(x: float, y: float) -> float:
    """Safely divide two numbers, returning 0 if denominator is 0.

    Args:
        x: Numerator
        y: Denominator

    Returns:
        Result of division, or 0 if denominator is 0
    """
    return x / y if y != 0 else 0


def xml_to_html(
    element: ET.Element, coords: Optional[List[float]] = None
) -> ET.Element:
    """Convert TEI XML table elements to HTML format.

    Transforms TEI-specific table markup to standard HTML table elements and
    adds coordinate information for visualization.

    Args:
        element: XML element tree containing table structure
        coords: Optional list of [x1, y1, x2, y2] coordinates for table boundaries

    Returns:
        Modified element tree with HTML table tags
    """
    # Mapping of TEI tags to HTML equivalents
    tag_mapping = {"row": "tr", "cell": "td"}

    # Mapping of TEI attributes to HTML equivalents
    attr_mapping = {"cols": "colspan", "rows": "rowspan"}

    for elem in element.iter():
        # Remove namespace prefix from tag names
        elem.tag = re.sub(r"\{.*\}", "", elem.tag)

        # Convert tags to HTML equivalents
        if elem.tag in tag_mapping:
            elem.tag = tag_mapping[elem.tag]

        # Convert attributes to HTML equivalents
        for old_attr, new_attr in attr_mapping.items():
            if old_attr in elem.attrib:
                elem.attrib[new_attr] = elem.attrib.pop(old_attr)

        # Add coordinate information to table element if available
        if elem.tag == "table" and coords is not None:
            elem.attrib["coords"] = str(coords)

    return element


def extract_page_sizes(
    root: ET.Element,
) -> Dict[int, Tuple[float, float, float, float]]:
    """Extract page dimensions from TEI XML root.

    Args:
        root: Root element of TEI XML document

    Returns:
        Dictionary mapping page numbers to (ulx, uly, lrx, lry) coordinates
    """
    page_sizes = {}
    for surface in root.findall(".//tei:surface", NAMESPACE):
        try:
            page_number = int(surface.attrib["n"])
            coords = [surface.attrib[key] for key in ["ulx", "uly", "lrx", "lry"]]
            page_sizes[page_number] = tuple(map(float, coords))
        except (KeyError, ValueError) as e:
            print(f"Warning: Skipping malformed surface element: {e}")
    return page_sizes


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """Get dimensions of an image file.

    Args:
        image_path: Path to image file

    Returns:
        Tuple of (width, height)
    """
    try:
        with Image.open(image_path) as img:
            return img.size
    except (IOError, OSError) as e:
        print(f"Warning: Could not read image {image_path}: {e}")
        return (0, 0)


def generate_json_pred(
    file_path: str, folder_im: str, is_brgm: bool = False
) -> Dict[str, Dict]:
    """Generate table predictions from TEI XML file.

    Args:
        file_path: Path to TEI XML file
        folder_im: Directory containing page images
        is_brgm: Whether processing BRGM dataset format

    Returns:
        Dictionary mapping page names to predictions containing boxes and HTML
    """
    file_name = os.path.basename(file_path)

    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"Error parsing XML file {file_path}: {e}")
        return {}

    # Extract page dimensions
    page_sizes = extract_page_sizes(root)
    tables = []

    # Process each table element
    for figure in root.findall(".//tei:table", NAMESPACE):
        coords = figure.attrib.get("coords")
        if not coords:
            continue

        try:
            coords_values = list(map(float, coords.split(",")))
            page = int(coords_values[0])
            ulx, uly, lrx, lry = page_sizes.get(page, (0, 0, 1, 1))

            # Calculate page dimensions
            page_width = lrx - ulx
            page_height = lry - uly
            x, y, w, h = coords_values[1:5]

            # Generate image path based on dataset format
            id_page = page if is_brgm else page - 1
            page_format = "-{:02d}" if is_brgm else "_{}"
            image_name = f"{file_name.split('.')[0]}{page_format.format(id_page)}.jpg"
            image_path = os.path.join(folder_im, image_name)

            # Get image dimensions and rescale coordinates
            img_width, img_height = get_image_dimensions(image_path)

            # Calculate rescaled coordinates
            x_rescaled = safe_divide(x * img_width, page_width)
            y_rescaled = safe_divide(y * img_height, page_height)
            w_rescaled = safe_divide(w * img_width, page_width)
            h_rescaled = safe_divide(h * img_height, page_height)

            bbox = [
                x_rescaled,
                y_rescaled,
                x_rescaled + w_rescaled,
                y_rescaled + h_rescaled,
            ]

            # Convert table to HTML
            figure = xml_to_html(figure, coords=bbox)
            table_xml = ET.tostring(figure, encoding="unicode", method="xml")
            tables.append({"page": id_page, "boxes": bbox, "html": table_xml})

        except (ValueError, IndexError) as e:
            print(f"Warning: Skipping malformed table coordinates in {file_path}: {e}")
            continue

    # Group predictions by page
    prediction = {}
    for page_num in set(t["page"] for t in tables):
        page_suffix = f"-{page_num:02d}.jpg" if is_brgm else f"_{page_num}.jpg"
        page_name = file_name.replace(TEI_XML_SUFFIX, page_suffix)

        pred = {"boxes": [], "html": []}
        for t in tables:
            if t["page"] == page_num:
                pred["boxes"].append(t["boxes"])
                pred["html"].append(t["html"])

        prediction[page_name] = pred

    return prediction


def get_resource_usage():
    """Captures current CPU and Memory footprint."""
    process = psutil.Process(os.getpid())
    return {
        "cpu_util_pct": psutil.cpu_percent(interval=0.1),
        "peak_ram_mb": process.memory_info().rss / (1024 * 1024),
    }


def save_benchmark(model_name, dataset_name, total_time, num_files, usage):
    """Permanently stores results in a CSV file."""
    file_path = "benchmark_results.csv"
    headers = [
        "timestamp",
        "model",
        "dataset",
        "total_time_sec",
        "throughput_fps",
        "peak_ram_mb",
        "cpu_util_pct",
    ]

    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_name,
                "dataset": dataset_name,
                "total_time_sec": round(total_time, 4),
                "throughput_fps": round(num_files / total_time, 2),
                "peak_ram_mb": round(usage["peak_ram_mb"], 2),
                "cpu_util_pct": usage["cpu_util_pct"],
            }
        )


def main() -> None:
    """Process all TEI XML files in input directory and save predictions."""
    args = get_args()

    # Ensure input/output directories exist
    if not os.path.isdir(args.XML_dir):
        raise FileNotFoundError(f"XML directory not found: {args.XML_dir}")
    if not os.path.isdir(args.im):
        raise FileNotFoundError(f"Image directory not found: {args.im}")
    os.makedirs(args.save_dir, exist_ok=True)

    # Process all XML files
    prediction = {}
    xml_files = [f for f in os.listdir(args.XML_dir) if f.endswith(TEI_XML_SUFFIX)]

    if not xml_files:
        print(f"Warning: No TEI XML files found in {args.XML_dir}")
        return

    for filename in tqdm(xml_files, desc="Processing TEI XML files"):
        full_path = os.path.join(args.XML_dir, filename)
        is_brgm = False # args.dataset.lower() == "brgm"

        try:
            pred = generate_json_pred(full_path, folder_im=args.im, is_brgm=is_brgm)
            prediction.update(pred)
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue

    # Save predictions
    output_path = os.path.join(args.save_dir, "predictions_grobid.json")
    try:
        with open(output_path, "w") as file:
            json.dump(prediction, file, indent=2)
        print(f"Successfully saved predictions to {output_path}")
    except IOError as e:
        print(f"Error saving predictions: {e}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    t1 = time.perf_counter()
    total_time = t1 - t0
    usage = get_resource_usage()
