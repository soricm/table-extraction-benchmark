<div align="center" xmlns="http://www.w3.org/1999/html">
<h1 align="center">
Benchmarking Table Extraction from Heterogeneous Scientific PDF Documents
</h1>
<a href="https://gitlab.inria.fr/msoric/table-extraction-benchmark/-/blob/main/docs/main.pdf?ref_type=heads">
    <img src="https://img.shields.io/badge/Preprint-Benchmark%20Table%20Extraction-b31b1b.svg?logo=arXiv" alt="Preprint">
</a>
<a href="https://gitlab.inria.fr/msoric/table-extraction-benchmark">
    <img src="https://img.shields.io/badge/GitLab-black?logo=gitlab&link=https%3A%2F%2Fgitlab.inria.fr%2Fmsoric%2Ftable-extraction-benchmarkds" alt="GitLab">
</a>
<a href="https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets">
    <img src="https://img.shields.io/badge/Hugging%20Face-Dataset-yellow?logo=hugging%20face&link=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fmarijanic%2Ftable-extraction-scientific-datasets" alt="Hugging Face Dataset">
</a>
<a href="https://dataset-tab.s3.eu-west-3.amazonaws.com/brgm/images/crgeos20211464151_v1_4.jpg">
    <img src="https://img.shields.io/badge/AWS-S3%20Bucket-%23ff9900?labelColor=black&link=https%3A%2F%2Fdataset-tab.s3.eu-west-3.amazonaws.com%2Fbrgm%2Fimages%2Fcrgeos20211464151_v1_4.jpg" alt="AWS S3 Bucket">
</a>
</div>

Code used for experiments in the paper _Benchmarking Table Extraction from Heterogeneous
Scientific PDF Documents_ ([preprint with appendix here](./docs/main.pdf))
The repository is forked from ["Table Transformer (TATR) repository"](https://github.com/microsoft/table-transformer/).

**Links**

- [Preprint: Benchmarking Table Extraction from Heterogeneous Scientific PDF Documents](./docs/main.pdf)
- [Hugging Face dataset (PubTables, Table-arXiv, Table-BRGM ICDAR-2013)](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets)
- Models used: [Camelot](https://github.com/camelot-dev/camelot), [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [PDFPlumber](https://github.com/jsvine/pdfplumber), [Grobid](https://github.com/kermitt2/grobid/tree/master), [Docling](https://github.com/docling-project/docling), [TATR](https://github.com/microsoft/table-transformer/), [VGT](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT), [TabPedia](https://github.com/sakura2233565548/TabPedia), [GOT-OCR 2.0](https://github.com/Ucas-HaoranWei/GOT-OCR2.0), [MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), [GPT-4.1](https://openai.com/index/gpt-4-1/), [Gemini 2.5 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro) and [Mathpix](https://mathpix.com/).

## Datasets

Datasets are available on the Hugging Face Dataset: [table-extraction-scientific-datasets](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets)

- PubTables
  - Subset of PubTables-Test dataset, enriched with HTML table ground truth
  - `/images`: 42,942 JPG files; one file for each page image
  - `/test`: 42,942 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 23,567 PDF files from which images are taken from
  - `/html`: 55,991 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 46,942 JSON files containing bounding boxes of tokens in images
- Table-arXiv
  - Dataset synthetically generated from LaTeX source files from arXiv preprints for ground truth generation.
  - `/images`: 36,869 JPG files; one file for each page image
  - `/test`: 5,327 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 2,488 PDF files from which images are taken from
  - `/html`: 6,441 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 40,261 JSON files containing bounding boxes of tokens in images
- Table-BRGM
  - Dataset manually annotated, domain-specific and comprises French and English geological reports sourced from a selection of BRGM
  - `/images`: 2003 JPG files; one file for each page image
  - `/test`: 251 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 26 PDF files from which images are taken from
  - `/html`: 346 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 2003 JSON files containing bounding boxes of tokens in images
- ICDAR-2013
  - Dataset manually corrected from the ICDAR-2013 competition, contains European Union and US Government PDF reports.
  - `/images`: 238 JPG files; one file for each page image
  - `/test`: 135 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 67 PDF files from which images are taken from
  - `/html`: 163 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 238 JSON files containing bounding boxes of tokens in images

## Models

We use different computer vision-based pre-trained models and baseline models.

- Python libraries: [Camelot](https://github.com/camelot-dev/camelot), [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [PDFPlumber](https://github.com/jsvine/pdfplumber), [Grobid](https://github.com/kermitt2/grobid/tree/master)
- Computer Vision-based methods: [Docling](https://github.com/docling-project/docling), [TATR](https://github.com/microsoft/table-transformer/), [VGT](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT)
- General VLMs: [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), [GPT-4.1](https://openai.com/index/gpt-4-1/), [Gemini 2.5 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro)
- Expert VLMs: [TabPedia](https://github.com/sakura2233565548/TabPedia), [GOT-OCR 2.0](https://github.com/Ucas-HaoranWei/GOT-OCR2.0), [MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR)

## Evaluation Metrics

### Table detection

- Precision, Recall @ IoU 50 %
- Expected Precision, expected Recall (IoU varying)
- Average Precision
- Model calibration with D-ECE

### Table strcuture recognition

- GriTS Topology, Content
- TEDS

### Table extraction

- Precision, Recall weighted by TSR metrics @ IoU 50 %

## Code Installation

See [/docs/ENVIRONMENT.md](./docs/ENVIRONMENT.md)

## Model Inference

For inference, run:

```
cd src/inference/
bash inference.bash model_name dataset save_dir
```

| Key          | Value                                                                                                     |
| ------------ | --------------------------------------------------------------------------------------------------------- |
| `model_name` | `cam`,`plum`,`pymu`,`doc`, `grobid`, `tatr`,`xy`,`vgt`, `pedia`, `got`, `monkey`, `gpt`, `gemini`, `qwen`, `mathpix` |
| `dataset`    | `pub`,`arx`,`brgm`,`icdar`                                                                                |
| `save_dir`   | Save direction                                                                                            |

It will generate scripts generate a `json` file with image name (PDF name and page number) as keys and as values: a dictionary with keys `html`, `boxes` and `scores` (when applicable).

For more details, see [/docs/INFERENCE.md](./docs/INFERENCE.md)

## Evaluation

To compute metrics for table extraction model:

```
./src/evaluation/run_eval.sh model_name dataset pred_dir evaluation_type save_dir
```

For more details, see [/docs/EVALUATION.md](./docs/EVALUATION.md)

## Citation

If you find this work useful, please consider citing our paper:

```
@misc{soric2025benchmarkingtableextractionheterogeneous,
      title={Benchmarking Table Extraction from Heterogeneous Scientific Extraction Documents},
      author={Marijan Soric and Cécile Gracianne and Ioana Manolescu and Pierre Senellart},
      year={2025},
      eprint={2511.16134},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2511.16134},
}
```
