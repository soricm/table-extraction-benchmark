"""Camelot table extraction implementation."""

import os
import camelot
import pdfplumber
import logging
from typing import Dict
from collections import defaultdict

from .table_extractor import TableExtractor

logger = logging.getLogger(__name__)


class CamelotExtractor(TableExtractor):
    """Table extraction using Camelot library."""

    def __init__(self, dataset: str, folder_pdf: str, folder_im: str, save_dir: str):
        """Initialize Camelot extractor.

        Args:
            dataset: Name of the dataset being processed
            folder_pdf: Path to PDF files
            folder_im: Path to image files
            save_dir: Path to save extracted tables
        """
        super().__init__("cam", dataset, folder_pdf, folder_im, save_dir)

    def _get_page_numbers(self, name: str) -> str:
        """Get relevant page numbers for PDF file.

        Args:
            name: Base name of PDF file without extension

        Returns:
            Page numbers as comma-separated string or 'all'
        """
        if self.dataset != "pub":
            return "all"

        pages = [
            str(int(f.split("_")[1].split(".")[0]) + 1)
            for f in os.listdir(self.folder_im)
            if f.startswith(name) and os.path.isfile(os.path.join(self.folder_im, f))
        ]
        return ",".join(pages)

    def generate_json_pred(self, filename: str) -> Dict:
        """Generate predictions using Camelot.

        Args:
            filename: Path to PDF file

        Returns:
            Dictionary of predictions per image
        """
        predictions = defaultdict(lambda: defaultdict(list))
        name = os.path.basename(filename).split(".")[0]
        pages = self._get_page_numbers(name)

        try:
            tables = camelot.read_pdf(filename, flavor="lattice", pages=pages)

            with pdfplumber.open(filename) as pdf:
                for table in tables:
                    # Skip empty tables
                    if table.df.map(lambda x: str(x).strip() == "").all().all():
                        continue

                    page_number = int(table.page)
                    page = pdf.pages[page_number - 1]  # Camelot is 1-based
                    image_id = self.get_image_id(name, page_number)

                    # Get image dimensions
                    image_path = os.path.join(self.folder_im, image_id)
                    dims = self.get_image_dims(image_path)
                    if not dims:
                        continue

                    # Convert coordinates
                    coords = self.convert_bbox_to_pixels(
                        table._bbox, page.width, page.height, dims[0], dims[1]
                    )

                    # Clean and format table data
                    table.df = table.df.map(
                        lambda x: (
                            x.replace("\t", " ").replace("\n", "")
                            if isinstance(x, str)
                            else x
                        )
                    )
                    html = table.df.to_html(index=False, header=False).replace("\n", "")

                    # Store predictions
                    predictions[image_id]["boxes"].append(coords)
                    predictions[image_id]["html"].append("".join(html.splitlines()))

        except Exception as e:
            logger.error(f"Error extracting tables from {filename}: {str(e)}")

        return predictions
