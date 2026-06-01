"""Usage:
python parse_gemini_jsonl.py --input_path /path/to/gemini_output.jsonl --output_path /path/to/predictions_gemini.json --images_path /path/to/images/
"""

import json
import json5
import re
import argparse
import ast
from tqdm import tqdm
from ..utils import convert_bbox, get_image_size

def extract_json_block(raw_text: str) -> str:
    """
    Extracts the content of a ```json ... ``` code block.
    """
    match = re.search(r"```json\s*(.*?)\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError("No ```json``` block found")

    return match.group(1)


def extract_html_block(raw_text: str) -> list[str]:
    """
    Returns a list of HTML strings.
    Works even if the surrounding JSON is invalid.
    """
    json_block = extract_json_block(raw_text)

    # Extract the html array text
    match = re.search(r'"html"\s*:\s*(\[[\s\S]*?\])\s*(,|\})', json_block)
    if not match:
        raise ValueError("No html field found")

    html_array_text = match.group(1)

    try:
        # Safely evaluate the list literal
        html_list = ast.literal_eval(html_array_text)
    except Exception as e:
        raise ValueError(f"Failed to parse html array: {e}")

    if not isinstance(html_list, list):
        # print("failed to parse html array as list")
        html_list = []
        # raise ValueError("html is not a list")

    return html_list


def normalize_llm_output(text: str) -> str:
    """
    Normalizes LLM output:
    - removes leading 'json\\n'
    - strips surrounding quotes
    """
    text = text.strip()

    # Remove leading "json\n"
    if text.lower().startswith('"json'):
        text = text.strip('"')
        text = text.replace("json\n", "", 1)

    return text


def extract_bracket_block(text: str, start_idx: int) -> str:
    """
    Extracts a bracket-balanced [...] block starting at start_idx.
    """
    depth = 0
    for i in range(start_idx, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]
    raise ValueError("Unbalanced brackets")


def parse_bbox(raw_text: str) -> list[list[int]]:
    text = normalize_llm_output(raw_text)

    # Find the start of the bbox array
    match = re.search(r'"bbox"\s*:\s*\[', text)
    if not match:
        raise ValueError("No bbox field found")

    start = match.end() - 1  # position of the first '['
    bbox_text = extract_bracket_block(text, start)

    # Remove invalid escapes like '\ '
    bbox_text = re.sub(r'\\(?![\\/"bfnrtu])', "", bbox_text)

    try:
        bbox = ast.literal_eval(bbox_text)
    except Exception as e:
        raise ValueError(f"Failed to parse bbox: {e}")

    return bbox


def process_jsonl(input_path, output_path, images_path):
    # with open("name_mapping.json", "r") as f:
    #     mapping = json.load(f)

    result = {}

    for line in tqdm(open(input_path, "r")):
        if not line.strip():
            continue

        entry = json.loads(line)
        key = entry.get("key")

        # Skip lines without a proper key
        if not key:
            continue

        # Extract content JSON from inside ```json ... ```
        response = entry.get("response", {})
        candidates = response.get("candidates", [])

        html = []
        bbox = []

        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])

            if parts:
                # print(f"Processing key: {key}")
                raw_text = parts[0].get("text", "")
                match = re.search(
                    r"```json\s*(.*?)\s*```", raw_text, re.DOTALL | re.IGNORECASE
                )
                if match:
                    extracted_json = match.group(1)
                    try:
                        parsed = json5.loads(extracted_json)
                        html = parsed.get("html", [])
                        bbox = parsed.get("bbox", [])
                        width, height = get_image_size(f"{images_path}/{key}")
                        bbox = convert_bbox(bbox, width, height)
                    except Exception as e:
                        pass
                else:
                    pass
            else:
                pass
        else:
            pass
        # key = mapping[key]

        result[key] = {"html": html, "boxes": bbox}

    # Save to output JSON
    with open(output_path, "w") as f:
        json.dump(result, f)

    print("DONE ->", output_path)


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--input_path", type=str, required=True)
    argument_parser.add_argument("--output_path", type=str, required=True)
    argument_parser.add_argument("--images_path", type=str, required=True)

    args = argument_parser.parse_args()

    process_jsonl(args.input_path, args.output_path, args.images_path)


if __name__ == "__main__":
    main()
