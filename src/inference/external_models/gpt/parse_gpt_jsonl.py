"""Usage:
python parse_gpt_jsonl.py --input_path /path/to/gpt_output.jsonl --output_path /path/to/parsed_output.json --images_path /path/to/images/
"""

import json
import json5
import re
import argparse
import ast
from typing import List, Any
from ..utils import convert_bbox, get_image_size

def process_jsonl(input_path, output_path, images_path):
    # with open("../name_mapping.json", "r") as f:
    #     mapping = json.load(f)

    result = {}

    with open(input_path, "r") as fh:
        for line in fh:
            if not line.strip():
                continue

            try:
                entry = json.loads(line)
            except Exception as e:
                print(f"Skipping invalid json line: {e}")
                continue

            # Prefer custom_id but fall back to id
            key = entry.get("custom_id") or entry.get("id")
            # key = mapping.get(key, key)  # remap if in mapping
            if not key:
                # skip entries without an identifier
                continue

            response = entry.get("response") or {}

            # Extract raw text content candidates from various response shapes
            texts: List[str] = []

            # Newer format: response.body is a dict with 'output' list
            body = response.get("body")
            outputs = []
            if isinstance(body, dict):
                outputs = body.get("output", [])
            elif isinstance(body, list):
                outputs = body
            else:
                # also allow top-level 'output' key
                outputs = response.get("output", []) or []

            for out in outputs:
                if not isinstance(out, dict):
                    continue
                # content may be under 'content' (list) -> items with 'text'
                content = out.get("content") or []
                if isinstance(content, dict):
                    # some variants may use dict
                    text = content.get("text")
                    if text:
                        texts.append(text)
                elif isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("text"):
                            texts.append(c.get("text"))

            # fallback: older shape where response itself contains 'body' as list of candidates
            if not texts:
                # try previous structure: response -> body -> [ { 'content': [ { 'text': ... } ] } ]
                body_list = (
                    response.get("body")
                    if isinstance(response.get("body"), list)
                    else None
                )
                if body_list:
                    try:
                        parts = body_list[0].get("content", [])
                        if parts and isinstance(parts, list) and parts[0].get("text"):
                            texts.append(parts[0].get("text"))
                    except Exception:
                        pass

            html: List[Any] = []
            bbox: List[Any] = []

            if not texts:
                print(f"No text candidates found for key: {key}")
                result[key] = {"html": html, "boxes": bbox}
                continue

            raw_text = texts[0]
            print(f"Processing key: {key}")

            # Attempt to extract JSON content from the raw_text
            extracted_json = extract_json_block(raw_text)
            if not extracted_json:
                print(f"No JSON found for key: {key}")
                result[key] = {"html": html, "boxes": bbox}
                continue

            try:
                parsed = json5.loads(extracted_json)
            except Exception:
                try:
                    # fallback to python literal if JSON5 fails
                    parsed = ast.literal_eval(extracted_json)
                except Exception as e:
                    print(f"Parsing error for key {key}: {e}")
                    print(extracted_json[:200])
                    result[key] = {"html": html, "boxes": bbox}
                    continue

            html = parsed.get("html", []) or []
            bbox_raw = parsed.get("bbox", []) or []
            # Get image size and convert boxes if needed
            img_path = f"{images_path.rstrip('/')}/{key}"
            try:
                width, height = get_image_size(img_path)
            except Exception:
                width, height = 0, 0

            bbox = convert_bbox(bbox_raw, width, height)
            result[key] = {"html": html, "boxes": bbox}

    # Save to output JSON
    with open(output_path, "w") as f:
        json.dump(result, f)

    print("DONE ->", output_path)


def extract_json_block(text: str) -> str:
    """Extract the first JSON-like block from a text string.

    Tries in order:
      - a ```json ... ``` code block
      - the first balanced `{...}` substring

    Returns the JSON substring or empty string if none found.
    """
    if not text:
        return ""

    # First look for ```json ... ``` code block
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)

    # If not found, find first balanced JSON object starting at first '{'
    start = text.find("{")
    if start == -1:
        return ""

    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    return ""


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--input_path", type=str, required=True)
    argument_parser.add_argument("--output_path", type=str, required=True)
    argument_parser.add_argument("--images_path", type=str, required=True)

    args = argument_parser.parse_args()

    process_jsonl(args.input_path, args.output_path, args.images_path)


if __name__ == "__main__":
    main()
