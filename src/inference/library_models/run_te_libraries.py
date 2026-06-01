"""Main script for running table extraction with Python libraries."""

import argparse
import logging
import os
import time
from typing import List
import psutil
import csv
from datetime import datetime

from src.inference.library_models.camelot_extractor import CamelotExtractor
from src.inference.library_models.pdfplumber_extractor import PDFPlumberExtractor
from src.inference.library_models.pymupdf_extractor import PyMuPDFExtractor
from src.inference.library_models.docling_extractor import DoclingExtractor

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="Extract tables from PDFs using various Python libraries"
    )
    parser.add_argument(
        "--model",
        choices=["plum", "cam", "pymu", "doc"],
        required=True,
        help="Library to use for extraction",
    )
    parser.add_argument(
        "--folder_pdf", required=True, help="Directory containing PDF files"
    )
    parser.add_argument("--list_pdf", help="Text file containing list of PDF filenames")
    parser.add_argument(
        "--folder_im", required=True, help="Directory containing page images"
    )
    parser.add_argument(
        "--save_dir", required=True, help="Directory to save predictions"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["pub", "arx", "brgm", "icdar", "fin"],
        help="Dataset being processed",
    )
    return parser.parse_args()


def get_pdf_files(args: argparse.Namespace) -> List[str]:
    """Get list of PDF files to process.

    Args:
        args: Parsed command line arguments

    Returns:
        List of PDF filenames
    """
    if args.list_pdf:
        with open(args.list_pdf, "r", encoding="utf-8") as f:
            return [line.strip() for line in f]

    return [
        filename
        for filename in os.listdir(args.folder_pdf)
        if filename.endswith(".pdf")
    ]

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
    """Main entry point."""
    t0 = time.perf_counter()
    args = parse_args()

    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)

    # Select appropriate extractor class
    extractors = {
        "cam": CamelotExtractor,
        "plum": PDFPlumberExtractor,
        "pymu": PyMuPDFExtractor,
        "doc": DoclingExtractor,
    }

    extractor_class = extractors.get(args.model)
    if not extractor_class:
        logger.error(f"Unknown model type: {args.model}")
        return

    # Initialize extractor
    extractor = extractor_class(
        dataset=args.dataset,
        folder_pdf=args.folder_pdf,
        folder_im=args.folder_im,
        save_dir=args.save_dir,
    )

    # Get list of PDF files
    pdf_files = get_pdf_files(args)
    logger.info(f"Processing {len(pdf_files)} PDF files")

    # Run extraction
    extractor.run_pred(pdf_files)
    t1 = time.perf_counter()
    total_time = t1 - t0
    usage = get_resource_usage()
    save_benchmark(args.model, args.dataset, total_time, len(pdf_files), usage)

    print(f"Benchmark saved. Throughput: {len(pdf_files)/total_time:.2f} files/sec")


if __name__ == "__main__":
    main()
