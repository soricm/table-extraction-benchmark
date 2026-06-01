"""Base class for table extraction implementations."""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import logging
from PIL import Image
import numpy as np
import json
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy and torch types."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.item()
        return super(NpEncoder, self).default(obj)


class TableExtractor(ABC):
    """Base class for table extraction implementations."""

    def __init__(
        self, model: str, dataset: str, folder_pdf: str, folder_im: str, save_dir: str
    ):
        """Initialize table extractor.

        Args:
            model: Name of the model/library being used
            dataset: Name of the dataset being processed
            folder_pdf: Path to PDF files
            folder_im: Path to image files
            save_dir: Path to save extracted tables
        """
        self.model = model
        self.dataset = dataset
        self.folder_pdf = folder_pdf
        self.folder_im = folder_im
        self.save_dir = save_dir

    def run_pred(self, pdf_files: List[str]) -> None:
        """Run predictions on a list of PDF files.

        Args:
            pdf_files: List of PDF filenames to process
        """
        predictions = {}
        for pdf_file in pdf_files:
            try:
                filename = os.path.join(self.folder_pdf, pdf_file)
                pred = self.generate_json_pred(filename)
                predictions.update(pred)
            except Exception as e:
                logger.error(f"Error processing {pdf_file}: {str(e)}")

        output_path = os.path.join(self.save_dir, f"predictions_{self.model}.json")
        self.save_json(predictions, output_path)

    def convert_bbox_to_pixels(
        self,
        bbox: List[float],
        pdf_width_pt: float,
        pdf_height_pt: float,
        img_width_px: int,
        img_height_px: int,
    ) -> List[float]:
        """Convert PDF coordinates to image pixel coordinates.

        Args:
            bbox: Bounding box coordinates [x0, y0, x1, y1] in PDF points
            pdf_width_pt: PDF page width in points
            pdf_height_pt: PDF page height in points
            img_width_px: Image width in pixels
            img_height_px: Image height in pixels

        Returns:
            Bounding box coordinates in pixels
        """
        x0_pt, y0_pt, x1_pt, y1_pt = bbox

        x0_px = x0_pt * (img_width_px / pdf_width_pt)
        x1_px = x1_pt * (img_width_px / pdf_width_pt)
        y0_px = y0_pt * (img_height_px / pdf_height_pt)
        y1_px = y1_pt * (img_height_px / pdf_height_pt)

        if self.model in ["cam", "doc"]:
            return [x0_px, img_height_px - y1_px, x1_px, img_height_px - y0_px]
        return [x0_px, y0_px, x1_px, y1_px]

    def get_image_dims(self, image_path: str) -> Optional[Tuple[int, int]]:
        """Get image dimensions safely.

        Args:
            image_path: Path to the image file

        Returns:
            Tuple of (width, height) or None if image cannot be opened
        """
        try:
            with Image.open(image_path) as img:
                return img.size
        except Exception as e:
            logger.error(f"Could not open image {image_path}: {str(e)}")
            return None

    def get_image_id(self, name: str, page_num: int) -> str:
        """Generate image ID based on dataset conventions.

        Args:
            name: Base name of the PDF file
            page_num: Page number

        Returns:
            Image ID string according to dataset convention
        """
        # if self.dataset == "brgm":
        #     return f"{name}-{page_num:02d}.jpg"
        return f"{name}_{page_num-1}.jpg"

    @staticmethod
    def list_to_html_table(data: List[List[str]]) -> List[str]:
        """Convert 2D list of data to HTML table markup.

        Args:
            data: 2D list of table cell contents

        Returns:
            List containing single HTML table string
        """
        html = ["<table>"]
        for row in data:
            html.append("<tr>")
            for cell in row:
                html.append(f"<td>{cell}</td>")
            html.append("</tr>")
        html.append("</table>")
        return ["".join(html)]

    @staticmethod
    def save_json(data: Dict, path: str) -> None:
        """Save dictionary as JSON with custom encoder.

        Args:
            data: Dictionary to save
            path: Output file path
        """
        with open(path, "w") as f:
            json.dump(data, f, cls=NpEncoder)

    @abstractmethod
    def generate_json_pred(self, filename: str) -> Dict:
        """Generate predictions for a single PDF file.

        Args:
            filename: Path to PDF file

        Returns:
            Dictionary of predictions
        """
        pass
