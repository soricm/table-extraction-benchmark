"""Mathpix PDF conversion with table extraction.

Converts a PDF using Mathpix API, then builds a final JSON file with:
- Keys: "{pdf_name}_{page_number}.jpg"
- Values: {"boxes": [[x1, y1, x2, y2], ...], "html": ["<table>...</table>", ...]}

Bounding boxes are converted to pixel coordinates matching the page images.
Table HTML is converted from the LaTeX tabular string in the JSON lines output.

Usage
# Image mode folder-im is both input and image-lookup folder
python run_mathpix.py api --folder-im ./images --output-dir ./output

# Same folder, no re-fetching, just rebuild predictions.json
python run_mathpix.py offline --folder-im ./images --output-dir ./output
"""

import os
import json
import re
import logging
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from PIL import Image
from pylatexenc.latex2text import LatexNodes2Text, get_default_latex_context_db
import os, requests, json, time

APP_ID = os.getenv("MP_ID_KEY")
APP_KEY = os.getenv("MP_KEY")
HEADERS = {"app_id": APP_ID, "app_key": APP_KEY}
logger = logging.getLogger(__name__)


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")


def convert_local_image(image_path: str) -> dict:
    """OCR a single image via Mathpix v3/text. Synchronous — full response returned."""
    options = {
        "math_inline_delimiters": ["$", "$"],
        "math_display_delimiters": ["$$", "$$"],
        "include_line_data": True,
    }
    with open(image_path, "rb") as f:
        r = requests.post(
            "https://api.mathpix.com/v3/text",
            headers=HEADERS,
            files={
                "file": (os.path.basename(image_path), f, "application/octet-stream")
            },
            data={"options_json": json.dumps(options)},
        )
    r.raise_for_status()
    return r.json()


def cnt_to_region(cnt: List[List[float]]) -> dict:
    """Convert a v3/text polygon contour to a {top_left_x, top_left_y, width, height} dict."""
    xs = [p[0] for p in cnt]
    ys = [p[1] for p in cnt]
    x0, y0 = min(xs), min(ys)
    x1, y1 = max(xs), max(ys)
    return {"top_left_x": x0, "top_left_y": y0, "width": x1 - x0, "height": y1 - y0}


def fetch_image_from_api(image_path: str, output_dir: str) -> Optional[str]:
    """Run one image through v3/text and save the response.

    Writes to ``output_dir/<image_stem>/result_lines.json``. Resume-friendly:
    skips the API call if the file already exists.
    """
    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]
    img_dir = os.path.join(output_dir, image_stem)
    os.makedirs(img_dir, exist_ok=True)
    json_path = os.path.join(img_dir, "result_lines.json")

    if os.path.isfile(json_path):
        logger.info(f"[{image_stem}] cached, skipping API call")
        return json_path

    try:
        response = convert_local_image(image_path)
    except Exception as e:
        logger.error(f"[{image_stem}] API error: {e}")
        return None

    if response.get("error"):
        logger.error(f"[{image_stem}] Mathpix error: {response['error']}")
        return None

    # Stash the original filename so the offline builder can find the image
    # (extension isn't recoverable from the subdir name alone).
    response["_image_name"] = image_name

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(response, f, indent=2)
    logger.info(f"[{image_stem}] saved {json_path}")
    return json_path


def fetch_folder_images_from_api(folder_im: str, output_dir: str) -> int:
    """Run every image in *folder_im* through v3/text."""
    images = sorted(f for f in os.listdir(folder_im) if f.lower().endswith(IMAGE_EXTS))
    if not images:
        logger.warning(f"No images found in {folder_im}")
        return 0

    logger.info(f"Found {len(images)} image(s) in {folder_im}")
    os.makedirs(output_dir, exist_ok=True)

    fetched = 0
    for i, image_file in enumerate(images, 1):
        logger.info(f"[{i}/{len(images)}] {image_file}")
        if (
            fetch_image_from_api(os.path.join(folder_im, image_file), output_dir)
            is not None
        ):
            fetched += 1

    logger.info(f"Fetched {fetched}/{len(images)} image(s)")
    return fetched


# ---------------------------------------------------------------------------
# Bbox conversion helpers
# ---------------------------------------------------------------------------


def convert_local_pdf(file_path: str) -> dict:
    """Upload a local PDF to Mathpix. Returns the response containing pdf_id."""
    options = {
        "math_inline_delimiters": ["$", "$"],
        "math_display_delimiters": ["$$", "$$"],
        "enable_tables_fallback": True,
    }
    with open(file_path, "rb") as f:
        r = requests.post(
            "https://api.mathpix.com/v3/pdf",
            headers=HEADERS,
            files={"file": (os.path.basename(file_path), f, "application/pdf")},
            data={"options_json": json.dumps(options)},
        )
    r.raise_for_status()
    return r.json()


def poll_processing_status(pdf_id: str, poll_interval: float = 5.0) -> dict:
    """Poll Mathpix until processing completes or errors out."""
    while True:
        r = requests.get(f"https://api.mathpix.com/v3/pdf/{pdf_id}", headers=HEADERS)
        r.raise_for_status()
        status = r.json()
        logger.info(
            f"Status: {status['status']}, {status.get('percent_done', 0)}% done"
        )
        if status["status"] in ("completed", "error"):
            return status
        time.sleep(poll_interval)


def download_lines_json(pdf_id: str, output_path: str) -> str:
    """Download the Mathpix lines JSON to *output_path*."""
    r = requests.get(
        f"https://api.mathpix.com/v3/pdf/{pdf_id}.lines.json", headers=HEADERS
    )
    r.raise_for_status()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(r.json(), f, indent=2)
    logger.info(f"Saved {output_path}")
    return output_path


def fetch_pdf_from_api(file_path: str, output_dir: str) -> Optional[str]:
    """Run one PDF through the Mathpix API and save its lines JSON.

    Writes to ``output_dir/<pdf_name>/result_lines.json``. If that file
    already exists, the API call is skipped (resume-friendly).

    Returns:
        Path to result_lines.json, or None on failure.
    """
    pdf_name = os.path.splitext(os.path.basename(file_path))[0]
    pdf_output_dir = os.path.join(output_dir, pdf_name)
    os.makedirs(pdf_output_dir, exist_ok=True)
    json_path = os.path.join(pdf_output_dir, "result_lines.json")

    if os.path.isfile(json_path):
        logger.info(f"[{pdf_name}] result_lines.json already exists, skipping API call")
        return json_path

    try:
        result = convert_local_pdf(file_path)
        pdf_id = result["pdf_id"]
        logger.info(f"[{pdf_name}] PDF ID: {pdf_id}")

        final_status = poll_processing_status(pdf_id)
        if final_status["status"] != "completed":
            logger.error(f"[{pdf_name}] Mathpix processing failed: {final_status}")
            return None

        return download_lines_json(pdf_id, json_path)
    except Exception as e:
        logger.error(f"[{pdf_name}] API error: {e}")
        return None


def fetch_folder_from_api(folder_pdf: str, output_dir: str) -> int:
    """Run every PDF in *folder_pdf* through the Mathpix API.

    Each PDF's lines JSON is saved under ``output_dir/<pdf_name>/result_lines.json``,
    matching the layout that the offline ``process_folder`` expects.

    Returns:
        Number of PDFs successfully fetched (or already cached).
    """
    pdf_files = sorted(f for f in os.listdir(folder_pdf) if f.lower().endswith(".pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {folder_pdf}")
        return 0

    logger.info(f"Found {len(pdf_files)} PDF(s) in {folder_pdf}")
    os.makedirs(output_dir, exist_ok=True)

    fetched = 0
    for i, pdf_file in enumerate(pdf_files, 1):
        file_path = os.path.join(folder_pdf, pdf_file)
        logger.info(f"[{i}/{len(pdf_files)}] {pdf_file}")
        if fetch_pdf_from_api(file_path, output_dir) is not None:
            fetched += 1

    logger.info(f"Fetched {fetched}/{len(pdf_files)} PDF(s)")
    return fetched


# ---------------------------------------------------------------------------
# Bbox conversion helpers
# ---------------------------------------------------------------------------


def region_to_pdf_bbox(region: dict) -> List[float]:
    """Convert a Mathpix region dict to a [x0, y0, x1, y1] bbox in page units.

    Args:
        region: Dict with keys top_left_x, top_left_y, width, height.

    Returns:
        [x0, y0, x1, y1] in page coordinate units.
    """
    x0 = region["top_left_x"]
    y0 = region["top_left_y"]
    x1 = x0 + region["width"]
    y1 = y0 + region["height"]
    return [x0, y0, x1, y1]


def convert_bbox_to_pixels(
    bbox: List[float],
    pdf_width_pt: float,
    pdf_height_pt: float,
    img_width_px: int,
    img_height_px: int,
) -> List[float]:
    """Convert PDF coordinates to image pixel coordinates.

    Args:
        bbox: Bounding box coordinates [x0, y0, x1, y1] in PDF points.
        pdf_width_pt: PDF page width in points.
        pdf_height_pt: PDF page height in points.
        img_width_px: Image width in pixels.
        img_height_px: Image height in pixels.

    Returns:
        Bounding box coordinates [x0, y0, x1, y1] in pixels.
    """
    x0_pt, y0_pt, x1_pt, y1_pt = bbox
    x0_px = x0_pt * (img_width_px / pdf_width_pt)
    x1_px = x1_pt * (img_width_px / pdf_width_pt)
    y0_px = y0_pt * (img_height_px / pdf_height_pt)
    y1_px = y1_pt * (img_height_px / pdf_height_pt)
    return [x0_px, y0_px, x1_px, y1_px]


def get_image_dims(image_path: str) -> Optional[Tuple[int, int]]:
    """Get (width, height) of an image file.

    Args:
        image_path: Path to the image file.

    Returns:
        (width, height) in pixels, or None if the file doesn't exist.
    """
    if not os.path.isfile(image_path):
        return None
    with Image.open(image_path) as img:
        return img.size  # (width, height)


# ---------------------------------------------------------------------------
# LaTeX tabular → clean HTML conversion
# ---------------------------------------------------------------------------


def _parse_cell(cell_text: str) -> Tuple[str, Optional[int], Optional[int]]:
    """Parse a single LaTeX cell, extracting multicolumn/multirow info."""
    text = cell_text.strip()
    colspan = None
    rowspan = None

    mc_match = re.match(r"\\multicolumn(?:\[[^\]]*\])?\{(\d+)\}", text)
    if mc_match:
        colspan = int(mc_match.group(1))
        rest = text[mc_match.end() :]
        _, rest = _extract_brace_group(rest)  # skip {spec}
        text, _ = _extract_brace_group(rest)  # get {content}

    mr_match = re.match(r"\\multirow(?:\[[^\]]*\])?\{(\d+)\}", text)
    if mr_match:
        rowspan = int(mr_match.group(1))
        rest = text[mr_match.end() :]
        _, rest = _extract_brace_group(rest)  # skip {width}
        text, _ = _extract_brace_group(rest)  # get {content}

    # Strip horizontal-rule leftovers that don't belong in cell text.
    text = re.sub(r"\\(?:hline|cline\{[^}]*\}|toprule|midrule|bottomrule)\s*", "", text)

    return _latex_to_unicode(text), colspan, rowspan


# ---------------------------------------------------------------------------
# LaTeX → Unicode text conversion
# ---------------------------------------------------------------------------

_L2T = LatexNodes2Text(
    math_mode="text",
    keep_comments=False,
    strict_latex_spaces=False,
    fill_text=False,
)


def _latex_to_unicode(text: str) -> str:
    """Convert LaTeX fragment to a plain Unicode string."""
    if not text:
        return ""
    try:
        out = _L2T.latex_to_text(text)
    except Exception:
        # pylatexenc can raise on malformed input; fall back to raw text.
        out = text
    # Collapse whitespace introduced by environment/command stripping.
    return re.sub(r"\s+", " ", out).strip()


def _extract_brace_group(s: str) -> Tuple[str, str]:
    """Extract the first ``{...}`` group from *s*, handling nesting.

    Returns:
        (content_inside_braces, remainder_after_closing_brace).
        If no brace group is found, returns (s.strip(), "").
    """
    s = s.lstrip()
    if not s or s[0] != "{":
        return s.strip(), ""
    depth = 0
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[1:i], s[i + 1 :]
    # Unmatched brace — return everything after the opening brace
    return s[1:], ""


def _strip_math_delimiters(text: str) -> str:
    """Remove ``$...$`` delimiters while respecting nested braces.

    Handles cases like ``$\\Delta \\mathcal{L}$`` and
    ``$\\left(\\frac{a}{b}\\right)^{n}$`` correctly.
    """
    result: List[str] = []
    i = 0
    while i < len(text):
        if text[i] == "$":
            # Find the matching closing $
            j = i + 1
            depth = 0
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                elif text[j] == "$" and depth == 0:
                    break
                j += 1
            # Append the content between the $ signs (no delimiters)
            result.append(text[i + 1 : j])
            i = j + 1
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


def _split_cells(row_text: str) -> List[str]:
    """Split a LaTeX row by ``&`` while respecting brace nesting.

    A naive split on '&' would break inside ``\\multicolumn{...}{...}{...}``.
    """
    cells: List[str] = []
    depth = 0
    current: List[str] = []
    for ch in row_text:
        if ch == "{":
            depth += 1
            current.append(ch)
        elif ch == "}":
            depth -= 1
            current.append(ch)
        elif ch == "&" and depth == 0:
            cells.append("".join(current))
            current = []
        else:
            current.append(ch)
    cells.append("".join(current))
    return cells


def latex_tabular_to_html(latex: str) -> str:
    """Convert a LaTeX tabular string to a clean HTML ``<table>``.

    Keeps only ``<table>``, ``<tr>``, ``<td>`` with ``rowspan``/``colspan``
    where applicable.  All LaTeX formatting commands are stripped.

    Args:
        latex: A string containing ``\\begin{tabular}...\\end{tabular}``.

    Returns:
        Clean HTML string like ``<table><tr><td>...</td></tr></table>``,
        or an empty string if parsing fails.
    """
    # Extract the outer tabular body (depth-aware to skip nested tabulars)
    body = _extract_outer_tabular_body(latex)
    if body is None:
        return ""

    # Flatten any nested \begin{tabular}...\end{tabular} inside cells
    # These are used for multi-line text; replace with space-joined lines
    body = _flatten_nested_tabulars(body)

    # Split into rows on \\  (the row delimiter)
    # \\ may be followed by \hline, [height], or whitespace
    raw_rows = re.split(r"\\\\(?:\s*\\hline)*\s*", body)

    html_rows: List[str] = []
    for raw_row in raw_rows:
        # Clean up leading/trailing \hline
        row_text = re.sub(r"\\hline\s*", "", raw_row).strip()
        if not row_text:
            continue

        cells = _split_cells(row_text)
        html_cells: List[str] = []
        for cell in cells:
            content, colspan, rowspan = _parse_cell(cell)
            attrs = ""
            if colspan and colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan and rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            html_cells.append(f"<td{attrs}>{content}</td>")

        if html_cells:
            html_rows.append("<tr>" + "".join(html_cells) + "</tr>")

    if not html_rows:
        return ""

    return "<table>" + "".join(html_rows) + "</table>"


def _extract_outer_tabular_body(latex: str) -> Optional[str]:
    """Extract the body of the outermost ``\\begin{tabular}{...}...\\end{tabular}``.

    Handles nested tabulars by tracking environment depth.

    Returns:
        The body string, or None if no outer tabular is found.
    """
    # Find the first \begin{tabular}{...}
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}", latex)
    if not m:
        return None
    body_start = m.end()

    # Walk forward tracking depth of tabular environments
    depth = 1
    pos = body_start
    begin_pat = re.compile(r"\\begin\{tabular\}")
    end_pat = re.compile(r"\\end\{tabular\}")

    while pos < len(latex) and depth > 0:
        next_begin = begin_pat.search(latex, pos)
        next_end = end_pat.search(latex, pos)

        if next_end is None:
            # No closing found — malformed
            return None

        # If a \begin comes before the next \end, increase depth
        if next_begin is not None and next_begin.start() < next_end.start():
            depth += 1
            pos = next_begin.end()
        else:
            depth -= 1
            if depth == 0:
                return latex[body_start : next_end.start()].strip()
            pos = next_end.end()

    return None


def _flatten_nested_tabulars(body: str) -> str:
    """Replace nested ``\\begin{tabular}...\\end{tabular}`` with flattened text.

    Inner tabulars are used for multi-line cell content.  The inner ``\\\\``
    line breaks and column separators are replaced with spaces.

    This operates iteratively (innermost first) until no nested tabulars remain.
    """
    pat = re.compile(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", re.DOTALL)
    prev = None
    result = body
    # Keep flattening until stable (handles multiply nested tabulars)
    while result != prev:
        prev = result

        def _flatten_match(m: re.Match) -> str:
            inner = m.group(1)
            # Replace \\ line breaks with space
            inner = re.sub(r"\\\\", " ", inner)
            # Remove \hline
            inner = re.sub(r"\\hline\s*", "", inner)
            # Collapse whitespace
            inner = re.sub(r"\s+", " ", inner).strip()
            return inner

        result = pat.sub(_flatten_match, result)
    return result


# ---------------------------------------------------------------------------
# Build the final predictions JSON
# ---------------------------------------------------------------------------
def _find_image_for_stem(stem: str, folder_im: str) -> Optional[str]:
    """Find an image file in *folder_im* whose stem matches *stem*."""
    for ext in IMAGE_EXTS:
        candidate = stem + ext
        if os.path.isfile(os.path.join(folder_im, candidate)):
            return candidate
    return None


def build_predictions(
    json_path: str,
    source_name: str,
    folder_im: str,
) -> Dict[str, Dict[str, list]]:
    """Build predictions from one result_lines.json.

    Handles two shapes:
    - v3/pdf:  {"pages": [{"page", "page_width", "page_height", "lines": [...]}, ...]}
    - v3/text: {"image_width", "image_height", "line_data": [...], "_image_name": "..."}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictions: Dict[str, Dict[str, list]] = defaultdict(
        lambda: {"boxes": [], "html": [], "scores": []}
    )

    # Normalize to a list of (image_key, page_w, page_h, lines)
    if "pages" in data:
        pages = []
        for page in data.get("pages", []):
            page_num = (page.get("page") or 1) - 1
            pw, ph = page.get("page_width"), page.get("page_height")
            if pw and ph:
                pages.append(
                    (f"{source_name}_{page_num}.jpg", pw, ph, page.get("lines", []))
                )
    else:
        image_name = data.get("_image_name") or _find_image_for_stem(
            source_name, folder_im
        )
        if image_name is None:
            logger.warning(f"No image found for {source_name}, skipping")
            return {}
        pages = [
            (
                image_name,
                data.get("image_width"),
                data.get("image_height"),
                data.get("line_data", []),
            )
        ]

    for image_key, page_w, page_h, lines in pages:
        if not page_w or not page_h:
            continue
        image_path = os.path.join(folder_im, image_key)
        dims = get_image_dims(image_path)
        if not dims:
            logger.warning(f"Image not found at {image_path}, skipping")
            continue
        img_w_px, img_h_px = dims

        for line in lines:
            if line.get("type") != "table":
                continue

            # Region from PDF format, or derived from v3/text polygon contour.
            region = line.get("region")
            if region is None and "cnt" in line:
                region = cnt_to_region(line["cnt"])
            if region is None:
                continue

            pdf_bbox = region_to_pdf_bbox(region)
            pixel_bbox = convert_bbox_to_pixels(
                pdf_bbox, page_w, page_h, img_w_px, img_h_px
            )
            predictions[image_key]["boxes"].append(pixel_bbox)
            predictions[image_key]["html"].append(
                latex_tabular_to_html(line.get("text", ""))
            )
            predictions[image_key]["scores"].append(line.get("confidence", ""))

    return dict(predictions)


# ---------------------------------------------------------------------------
# Main — offline mode (no API calls)
# ---------------------------------------------------------------------------


def process_folder(output_dir: str, folder_im: str) -> Dict[str, Dict[str, list]]:
    """Build predictions from existing result_lines.json files.

    Layout:
        output_dir/
            <source_name>/        # PDF name OR image stem
                result_lines.json
    """
    all_predictions: Dict[str, Dict[str, list]] = {}

    subdirs = sorted(
        d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))
    )
    if not subdirs:
        logger.warning(f"No sub-directories found in {output_dir}")
        return {}

    found = 0
    for source_name in subdirs:
        json_path = os.path.join(output_dir, source_name, "result_lines.json")
        if not os.path.isfile(json_path):
            continue
        found += 1
        logger.info(f"[{found}] Processing {source_name}")

        try:
            preds = build_predictions(json_path, source_name, folder_im)
            all_predictions.update(preds)
            logger.info(
                f"  → {sum(len(v['boxes']) for v in preds.values())} table(s) "
                f"across {len(preds)} page(s)"
            )
        except Exception as e:
            logger.error(f"Error processing {source_name}: {e}")
            continue

    if found == 0:
        logger.warning(
            f"No result_lines.json found in any sub-directory of {output_dir}"
        )
        return {}

    out_path = os.path.join(output_dir, "predictions.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2)
    logger.info(
        f"Saved merged predictions to {out_path} ({len(all_predictions)} pages)"
    )

    return all_predictions


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    parser = argparse.ArgumentParser(description="Mathpix table extraction pipeline")
    parser.add_argument("mode", choices=["api", "offline"])
    parser.add_argument(
        "--input-type",
        choices=["image", "pdf"],
        default="image",
        help="api mode: type of input (default: image)",
    )
    parser.add_argument(
        "--folder-pdf", help="Folder of PDFs (api mode + --input-type pdf)"
    )
    parser.add_argument("--folder-im", default="./images", help="Folder of page images")
    parser.add_argument("--output-dir", default="./output")
    args = parser.parse_args()

    if args.mode == "api":
        if not APP_ID or not APP_KEY:
            parser.error("MP_ID_KEY and MP_KEY env vars must be set for api mode")
        if args.input_type == "image":
            fetch_folder_images_from_api(args.folder_im, args.output_dir)
        else:
            if not args.folder_pdf:
                parser.error("--folder-pdf is required when --input-type pdf")
            fetch_folder_from_api(args.folder_pdf, args.output_dir)

    # Both modes finish with the offline merge.
    preds = process_folder(args.output_dir, args.folder_im)

    total = sum(len(v["boxes"]) for v in preds.values())
    print(f"\n{'='*50}\nTotal: {len(preds)} image(s), {total} table(s)")
    for k, v in preds.items():
        print(f"  {k}: {len(v['boxes'])} table(s)")
