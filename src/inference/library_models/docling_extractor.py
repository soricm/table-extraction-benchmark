"""Docling table extraction implementation."""

import os
import logging
from typing import Dict, List, Optional
from collections import defaultdict
from pathlib import Path
from docling.document_converter import DocumentConverter

from .table_extractor import TableExtractor

logger = logging.getLogger(__name__)


def get_cell_boundary(cell_list: List, pos: str) -> Optional[float]:
    """Get boundary position from cell list.

    Args:
        cell_list: List of cells
        pos: Position to get ('t', 'b', 'r', 'l')

    Returns:
        Boundary position or None
    """
    if not cell_list:
        return None

    val = getattr(cell_list[0].bbox, pos, None)
    return val


class DoclingExtractor(TableExtractor):
    """Table extraction using Docling library."""

    def __init__(self, dataset: str, folder_pdf: str, folder_im: str, save_dir: str):
        """Initialize Docling extractor.

        Args:
            dataset: Name of the dataset being processed
            folder_pdf: Path to PDF files
            folder_im: Path to image files
            save_dir: Path to save extracted tables
        """
        super().__init__("doc", dataset, folder_pdf, folder_im, save_dir)
        self.converter = DocumentConverter()

    def _get_valid_pages(self, name: str) -> set:
        """Get set of valid page numbers for the document.

        Args:
            name: Base name of PDF file without extension

        Returns:
            Set of valid page numbers
        """
        if self.dataset != "pub":
            return set()  # Empty set means process all pages

        return {
            int(f.split("_")[1].split(".")[0]) + 1
            for f in os.listdir(self.folder_im)
            if f.startswith(name) and os.path.isfile(os.path.join(self.folder_im, f))
        }

    def generate_json_pred(self, filename: str) -> Dict:
        """Generate predictions using Docling.

        Args:
            filename: Path to PDF file

        Returns:
            Dictionary of predictions per image
        """
        predictions = defaultdict(lambda: defaultdict(list))
        name = os.path.basename(filename).split(".")[0]
        valid_pages = self._get_valid_pages(name)

        # try:
        # Convert PDF using Docling
        input_path: Path = Path(filename)
        conv_result: docling.datamodel.document.ConversionResult = (
            self.converter.convert(input_path)
        )
        page_sizes = conv_result.document.pages

        # print(f"{type(conv_result)=}")
        # print(f"{conv_result.confidence=}")
        # Process each table
        for table in conv_result.document.tables:
            page_num = table.prov[0].page_no

            # Skip pages not in valid set (if any)
            if valid_pages and page_num not in valid_pages:
                continue

            image_id = self.get_image_id(name, page_num)
            image_path = os.path.join(self.folder_im, image_id)
            dims = self.get_image_dims(image_path)
            if not dims:
                continue

            # Get table bounds
            cell = table.prov[0].bbox
            tab_bbox = [getattr(cell, loc) for loc in ["l", "b", "r", "t"]]
            # Convert coordinates
            coords = self.convert_bbox_to_pixels(
                tab_bbox,
                page_sizes[page_num].size.width,
                page_sizes[page_num].size.height,
                dims[0],
                dims[1],
            )
            predictions[image_id]["boxes"].append(coords)
            predictions[image_id]["html"].append(table.export_to_html())


        return predictions
