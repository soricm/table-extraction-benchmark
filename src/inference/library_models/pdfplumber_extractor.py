"""PDFPlumber table extraction implementation."""

import os
import pdfplumber
import logging
from typing import Dict

from .table_extractor import TableExtractor

logger = logging.getLogger(__name__)


class PDFPlumberExtractor(TableExtractor):
    """Table extraction using PDFPlumber library."""

    def __init__(self, dataset: str, folder_pdf: str, folder_im: str, save_dir: str):
        """Initialize PDFPlumber extractor.

        Args:
            dataset: Name of the dataset being processed
            folder_pdf: Path to PDF files
            folder_im: Path to image files
            save_dir: Path to save extracted tables
        """
        super().__init__("plum", dataset, folder_pdf, folder_im, save_dir)

    def generate_json_pred(self, filename: str) -> Dict:
        """Generate predictions using PDFPlumber.

        Args:
            filename: Path to PDF file

        Returns:
            Dictionary of predictions per image
        """
        predictions = {}
        name = os.path.basename(filename).split(".")[0]

        try:
            with pdfplumber.open(filename) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    try:
                        tables = page.find_tables()
                        if not tables:
                            continue

                        pred = {"boxes": [], "html": []}

                        for table in tables:
                            page_num = table.page.page_number
                            image_id = self.get_image_id(name, page_num)

                            # Get image dimensions
                            image_path = os.path.join(self.folder_im, image_id)
                            dims = self.get_image_dims(image_path)
                            if not dims:
                                continue

                            # Convert coordinates
                            coords = self.convert_bbox_to_pixels(
                                table.bbox,
                                table.page.width,
                                table.page.height,
                                dims[0],
                                dims[1],
                            )

                            pred["boxes"].append(coords)
                            pred["html"].append(
                                self.list_to_html_table(table.extract())
                            )
                            predictions[image_id] = pred

                    except Exception as e:
                        logger.error(
                            f"Error processing page {page_idx} in {filename}: {str(e)}"
                        )
                        continue

        except Exception as e:
            logger.error(f"Error opening {filename}: {str(e)}")

        return predictions
