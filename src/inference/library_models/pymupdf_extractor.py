"""PyMuPDF table extraction implementation."""

import os
import pymupdf
import logging
from typing import Dict
from collections import defaultdict

from .table_extractor import TableExtractor

logger = logging.getLogger(__name__)


class PyMuPDFExtractor(TableExtractor):
    """Table extraction using PyMuPDF library."""

    def __init__(self, dataset: str, folder_pdf: str, folder_im: str, save_dir: str):
        """Initialize PyMuPDF extractor.

        Args:
            dataset: Name of the dataset being processed
            folder_pdf: Path to PDF files
            folder_im: Path to image files
            save_dir: Path to save extracted tables
        """
        super().__init__("pymu", dataset, folder_pdf, folder_im, save_dir)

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
        """Generate predictions using PyMuPDF.

        Args:
            filename: Path to PDF file

        Returns:
            Dictionary of predictions per image
        """
        predictions = defaultdict(lambda: defaultdict(list))
        name = os.path.basename(filename).split(".")[0]
        valid_pages = self._get_valid_pages(name)

        try:
            doc = pymupdf.open(filename)
            for page in doc:
                page_num = page.number + 1

                # Skip pages not in valid set (if any)
                if valid_pages and page_num not in valid_pages:
                    continue

                try:
                    tabs = page.find_tables()
                    if not tabs.tables:
                        continue

                    image_id = self.get_image_id(name, page_num)
                    image_path = os.path.join(self.folder_im, image_id)
                    dims = self.get_image_dims(image_path)
                    if not dims:
                        continue

                    for tab in tabs:
                        # Convert coordinates
                        coords = self.convert_bbox_to_pixels(
                            tab.bbox,
                            page.mediabox_size.x,
                            page.mediabox_size.y,
                            dims[0],
                            dims[1],
                        )

                        predictions[image_id]["boxes"].append(coords)
                        predictions[image_id]["html"].append(
                            self.list_to_html_table(tab.extract())
                        )

                except Exception as e:
                    logger.error(
                        f"Error processing tables in page {page_num} of {filename}: {str(e)}"
                    )
                    continue

        except Exception as e:
            logger.error(f"Error opening {filename}: {str(e)}")

        return predictions
