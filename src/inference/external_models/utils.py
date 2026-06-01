"""Shared utilities for table extraction pipeline."""

import json
import re
import ast
from typing import Any
from PIL import Image


PROMPT = (
    "You are an expert table extraction and HTML formatting engine. "
    "Task: Analyze the provided image to identify all tables. "
    "For each table found, extract the data as a single, valid, and complete HTML table. "
    "If no tables are present, output empty lists for both keys. "
    "Output Format must be a single JSON object, with keys: "
    "`html`: list[str] (one string per extracted table), "
    "`bbox`: list[list[int, int, int, int]] (one bounding box list per extracted table). "
    "The lists for `html` and `bbox` MUST have the same length. "
    "'html' elements: Each string must be the complete, valid HTML table code, "
    "starting with `<table>` and ending with `</table>`. "
    "'bbox' elements: Each inner list must be the bounding box "
    "`[x_top_left, y_top_left, x_bottom_right, y_bottom_right]` for the corresponding "
    "table in the 'html' list, with coordinates normalized to the 0-1000 range. "
    'If no tables are found, output the JSON: `{"html": [], "bbox": []}`. '
    "EACH string value inside the `html` list MUST NOT contain any newline characters "
    "(`\\n` or similar). It must be a single continuous line of text. "
    "The output HTML must be perfectly rectangular: every row must have the same column "
    "count. Use `rowspan` and `colspan` only when necessary to achieve correct structure "
    "and alignment. "
    "All HTML special characters within table cells (e.g., in `<td>` or `<th>` content) "
    "**MUST** be properly escaped: `<` must be `&lt;`, `>` must be `&gt;`, "
    "`&` must be `&amp;`."
)


def save_requests(json_file_path: str, requests_data: list[dict]) -> None:
    """Write a list of request dicts to a JSONL file."""
    with open(json_file_path, "w") as f:
        for req in requests_data:
            f.write(json.dumps(req) + "\n")


def get_image_size(image_path: str) -> tuple[int, int]:
    """Return (width, height) of an image file."""
    with Image.open(image_path) as img:
        return img.size


def convert_bbox(
    bbox_all: list[Any], width: int, height: int
) -> list[list[float]]:
    """Convert a list of bounding boxes to absolute pixel coordinates.

    Handles three input formats automatically:
      - Relative  [0..1]    — multiplied by width/height
      - Per-mille [0..1000] — divided by 1000, then multiplied
      - Absolute  (pixels)  — returned as-is

    Args:
        bbox_all: List of boxes, each as [x1, y1, x2, y2].
        width:    Image width in pixels.
        height:   Image height in pixels.

    Returns:
        List of boxes in absolute pixel coordinates.
    """
    if not width or not height:
        return bbox_all

    result = []
    for box in bbox_all:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        x1, y1, x2, y2 = box[:4]
        max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))

        if all(0 <= v <= 1 for v in (x1, y1, x2, y2)):
            # Relative [0..1]
            result.append([x1 * width, y1 * height, x2 * width, y2 * height])
        elif max_coord <= 1000:
            # Per-mille [0..1000]
            result.append([
                x1 / 1000 * width,
                y1 / 1000 * height,
                x2 / 1000 * width,
                y2 / 1000 * height,
            ])
        else:
            # Already absolute pixels
            result.append([x1, y1, x2, y2])

    return result


def extract_json_block(text: str) -> str:
    """Extract the first JSON-like block from a text string.

    Tries in order:
      1. A ```json ... ``` fenced code block.
      2. The first balanced ``{...}`` substring.

    Returns the JSON substring, or an empty string if none found.
    """
    if not text:
        return ""

    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)

    start = text.find("{")
    if start == -1:
        return ""

    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    return ""


def parse_llm_json(
    raw_text: str, key: str
) -> tuple[list[str], list[Any]]:
    """Parse LLM output text into (html, bbox) lists.

    Args:
        raw_text: Raw string output from the model.
        key:      Identifier used only for logging.

    Returns:
        A (html, bbox_raw) tuple; both lists are empty on failure.
    """
    import json5

    extracted = extract_json_block(raw_text)
    if not extracted:
        print(f"No JSON block found for key: {key}")
        return [], []

    try:
        parsed = json5.loads(extracted)
    except Exception:
        try:
            parsed = ast.literal_eval(extracted)
        except Exception as e:
            print(f"Parse error for key {key}: {e}")
            return [], []

    return parsed.get("html") or [], parsed.get("bbox") or []