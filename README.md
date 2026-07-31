<div align="center" xmlns="http://www.w3.org/1999/html">
<h1 align="center">
Benchmarking Table Extraction from Heterogeneous Scientific PDF Documents
</h1>
<a href="https://doi.org/10.1145/3770855.3817462">
    <img src="https://img.shields.io/badge/Paper-10.1145%2F3770855.3817462-%230085CA?logo=acm&logoColor=white" alt="Published paper">
</a>
<a href="https://arxiv.org/abs/2511.16134">
    <img src="https://img.shields.io/badge/Extended%20version-arXiv%3A2511.16134-b31b1b.svg?logo=arXiv" alt="Extended version on arXiv">
</a>
<a href="https://doi.org/10.5281/zenodo.20486311">
    <img src="https://img.shields.io/badge/Code-10.5281%2Fzenodo.20486311-%231682D4?logo=zenodo&logoColor=white" alt="Code archived on Zenodo">
</a>
<a href="https://github.com/soricm/table-extraction-benchmark">
    <img src="https://img.shields.io/badge/GitHub-black?logo=github&link=https%3A%2F%2Fgithub.com%2Fsoricm%2Ftable-extraction-benchmark" alt="GitHub">
</a>
<a href="https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets">
    <img src="https://img.shields.io/badge/Hugging%20Face-Dataset-yellow?logo=hugging%20face&link=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fmarijanic%2Ftable-extraction-scientific-datasets" alt="Hugging Face Dataset">
</a>
</div>

Code used for experiments in the paper _Benchmarking Table Extraction from Heterogeneous
Scientific PDF Documents_ ([extended version with appendix here](./docs/main.pdf)).
The repository is forked from ["Table Transformer (TATR) repository"](https://github.com/microsoft/table-transformer/).

**Links**

- [Published paper](https://doi.org/10.1145/3770855.3817462) (DOI `10.1145/3770855.3817462`)
- [Extended version with appendix](https://arxiv.org/abs/2511.16134) (arXiv:2511.16134, also in [`docs/main.pdf`](./docs/main.pdf))
- [This code, archived on Zenodo](https://doi.org/10.5281/zenodo.20486311) (DOI `10.5281/zenodo.20486311`)
- [Hugging Face dataset (PubTables, Table-arXiv, Table-BRGM ICDAR-2013)](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets)
- Models used: [Camelot](https://github.com/camelot-dev/camelot), [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [PDFPlumber](https://github.com/jsvine/pdfplumber), [Grobid](https://github.com/kermitt2/grobid/tree/master), [Docling](https://github.com/docling-project/docling), [TATR](https://github.com/microsoft/table-transformer/), [VGT](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT), [TabPedia](https://github.com/sakura2233565548/TabPedia), [GOT-OCR 2.0](https://github.com/Ucas-HaoranWei/GOT-OCR2.0), [MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), [GPT-4.1](https://openai.com/index/gpt-4-1/), [Gemini 2.5 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro) and [Mathpix](https://mathpix.com/).

## Datasets

Datasets are available on the Hugging Face Dataset: [table-extraction-scientific-datasets](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets)

- PubTables
  - Subset of PubTables-Test dataset, enriched with HTML table ground truth
  - `/images`: 46,942 JPG files; one file for each page image
  - `/test`: 46,942 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 23,567 PDF files from which images are taken from
  - `/html`: 55,991 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 46,942 JSON files containing bounding boxes of tokens in images
- Table-arXiv (**generation recipe only**)
  - Dataset synthetically generated from LaTeX source files from arXiv preprints for ground truth generation.
  - arXiv preprints are covered by the [arXiv.org non-exclusive license to distribute](https://arxiv.org/licenses/assumed-1991-2003/license.html), which does not grant us redistribution rights. That restriction carries over to the page images, PDFs and table crops derived from them, so the dataset itself is not published. We release the paper list (`table-arxiv-pdf-list.csv`, 2,488 entries as `arxiv_id, pdf_url, license`) and the code that rebuilds the dataset from it, in [`scripts/table-arxiv-generate/`](./scripts/table-arxiv-generate/).
  - Regenerating from that list reproduces 36,869 page images, 5,327 PASCAL VOC XML annotations, 2,488 PDFs, 6,441 table HTML files and 40,261 word-box JSON files.
- Table-BRGM
  - Dataset manually annotated, domain-specific and comprises French and English geological reports sourced from a selection of BRGM
  - `/images`: 2003 JPG files; one file for each page image
  - `/test`: 251 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 26 PDF files from which images are taken from
  - `/html`: 346 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 2003 JSON files containing bounding boxes of tokens in images
  - `/grid`: 2003 pickle files holding the tokenizer grid input (`input_ids` and per-token bounding boxes) consumed by VGT
- ICDAR-2013
  - Dataset manually corrected from the ICDAR-2013 competition, contains European Union and US Government PDF reports.
  - `/images`: 238 JPG files; one file for each page image
  - `/test`: 135 XML files containing bounding boxes in PASCAL VOC format
  - `/pdfs`: 67 PDF files from which images are taken from
  - `/html`: 163 HTML files containing extracted tables with in HTML mark-up
  - `/word`: 238 JSON files containing bounding boxes of tokens in images
  - `/grid`: 238 pickle files holding the tokenizer grid input (`input_ids` and per-token bounding boxes) consumed by VGT

## Models

We use different computer vision-based pre-trained models and baseline models.

- Python libraries: [Camelot](https://github.com/camelot-dev/camelot), [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [PDFPlumber](https://github.com/jsvine/pdfplumber), [Grobid](https://github.com/kermitt2/grobid/tree/master)
- Computer Vision-based methods: [Docling](https://github.com/docling-project/docling), [TATR](https://github.com/microsoft/table-transformer/), [VGT](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT)
- General VLMs: [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), [GPT-4.1](https://openai.com/index/gpt-4-1/), [Gemini 2.5 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro)
- Expert VLMs: [TabPedia](https://github.com/sakura2233565548/TabPedia), [GOT-OCR 2.0](https://github.com/Ucas-HaoranWei/GOT-OCR2.0), [MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR)
- Commercial API: [Mathpix](https://mathpix.com/)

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

## Results

**The scores below are $F_1^{\text{TEDS}}$**, the end-to-end table extraction F1 whose
per-table contribution is weighted by the TEDS structure-recognition score, as defined in
Section 5.3 of [`docs/main.pdf`](./docs/main.pdf). It is **not** a plain TEDS score: a
table only contributes if table detection matched it, so the number folds detection and
structure recognition into a single end-to-end figure. See the paper for the definitions
of $P^{\text{TSR}}$, $R^{\text{TSR}}$ and the other metrics.

Detection is matched two ways, giving two variants:

- **bbox TE** (paper Table 4): a table counts as detected when IoU with the ground truth
  exceeds $\theta_J = 0.5$.
- **txt TE** (paper Table 8): for methods that emit no bounding boxes, IoU is replaced by
  the Jaccard index over 2-grams of the table's text content.

GOT-OCR 2.0 appears only under txt, since it outputs no bounding boxes. TATR, XY and VGT
emit confidence scores, so they are reported separately with
[average precision](#probabilistic-models-ap) below.

### bbox TE

| Model | PubTables | Table-arXiv | Table-BRGM | ICDAR-2013 |
| --- | --- | --- | --- | --- |
| Camelot | 0.20 | 0.13 | 0.68 | 0.50 |
| PDFPlumber | 0.22 | 0.12 | 0.54 | 0.41 |
| PyMuPDF | 0.27 | 0.17 | 0.62 | 0.49 |
| Grobid | 0.47 | 0.28 | 0.06 | 0.11 |
| Docling | 0.86 | 0.69 | 0.79 | 0.90 |
| TabPedia | TO | TO | TO | TO |
| MonkeyOCR | 0.87 | 0.78 | 0.84 | 0.87 |
| Qwen2.5-VL | 0.54 | 0.33 | 0.24 | 0.64 |
| GPT-4.1 | 0.36* | 0.20 | 0.27 | 0.53 |
| Gemini 2.5 Pro | 0.74* | 0.35 | 0.39 | 0.71 |
| Mathpix | 0.88 | 0.79 | 0.82 | 0.89 |

### txt TE

| Model | PubTables | Table-arXiv | Table-BRGM | ICDAR-2013 |
| --- | --- | --- | --- | --- |
| Camelot | 0.20 | 0.08 | 0.67 | 0.50 |
| PDFPlumber | 0.19 | 0.07 | 0.48 | 0.38 |
| PyMuPDF | 0.23 | 0.10 | 0.56 | 0.47 |
| Grobid | 0.46 | 0.24 | 0.04 | 0.09 |
| Docling | 0.85 | 0.60 | 0.74 | 0.94 |
| GOT-OCR 2.0 | 0.31 | 0.12 | 0.05 | 0.25 |
| MonkeyOCR | 0.86 | 0.59 | 0.73 | 0.91 |
| Qwen2.5-VL | 0.77 | 0.44 | 0.62 | 0.85 |
| GPT-4.1 | 0.56* | 0.25 | 0.39 | 0.79 |
| Gemini 2.5 Pro | 0.75* | 0.24 | 0.39 | 0.74 |
| Mathpix | 0.85 | 0.61 | 0.81 | 0.90 |

`TO`: TabPedia's TSR phase was interrupted on every dataset after exceeding the allocated
GPU hours, so it has no $F_1^{\text{TEDS}}$. Its table **detection** did complete
($F_1^{\text{bbox}}$ of 0.99, 0.26, 0.26 and 0.69 respectively); see paper Table 4.

`*`: for GPT-4.1 and Gemini 2.5 Pro on PubTables, inference was stopped at 40k of the 47k
images after 1,500 USD of budget, so those scores cover a subset.

### Probabilistic models (AP)

TATR, XY and VGT attach a confidence score to each detection, so a single operating point
would misrepresent them. They are scored instead with $\text{AP}^{\text{TEDS}}$, the area
under the TEDS-weighted precision–recall curve obtained by sweeping the confidence
threshold. This is the metric of Table 3 in the paper, where the three appear as `TATR`,
`XY+TATR` and `VGT+TATR-struct`.

| Model | Variant | PubTables | Table-arXiv | Table-BRGM | ICDAR-2013 |
| --- | --- | --- | --- | --- | --- |
| TATR | bbox | 0.80 | 0.52 | 0.64 | 0.76 |
| TATR | txt | 0.79 | 0.36 | 0.61 | 0.78 |
| XY | bbox | 0.78 | 0.51 | 0.73 | 0.71 |
| XY | txt | 0.77 | 0.37 | 0.68 | 0.73 |
| VGT | bbox | 0.70 | 0.40 | 0.14 | 0.35 |
| VGT | txt | 0.64 | 0.14 | 0.04 | 0.15 |

The paper's Table 3 covers the bbox variant only; the txt rows are computed here from the
same evaluation files. The bbox values reproduce Table 3 exactly on PubTables, Table-arXiv
and Table-BRGM. They differ on ICDAR-2013, where the paper reports 0.66, 0.63 and 0.34
against 0.76, 0.71 and 0.35 here, because the ICDAR-2013 evaluation was rerun after the
paper was written.

Because these three take the AP path, the `TEDS` column of the shipped CSVs holds
$\text{AP}^{\text{TEDS}}$ for them and $F_1^{\text{TEDS}}$ for every other model. The split
is set by the third field of `MODELS_RAW` in
[`src/utils/plotting.py`](./src/utils/plotting.py).

The full breakdown, the raw model predictions and the per-file evaluation scores are
published under `experience-data/` in the
[Hugging Face dataset](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets):

- `<dataset>-predictions.tar.gz`: one `predictions_<model>.json` per system, the raw
  extraction output before scoring.
- `<dataset>-results.tar.gz`: the evaluation scores as
  `results_<model>_final_<bbox|token>.json`, plus a `manifest.json` recording the
  provenance and sha256 of every file.
- `benchmark-results-bbox.csv` and `benchmark-results-token.csv`: the aggregate tables
  above with all four metrics. Their columns map to the paper's notation as
  `Raw` = $F_1^{\text{bbox}}$ (resp. $F_1^{\text{txt}}$) for table detection, then
  `Topology` = $F_1^{\text{Top}}$, `Content` = $F_1^{\text{Con}}$ and
  `TEDS` = $F_1^{\text{TEDS}}$ for extraction, with the AP equivalents for TATR, XY and
  VGT. Note that the TabPedia rows repeat its detection score across the three extraction
  columns, because its TSR phase never finished; read those as `TO`, not as scores.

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
