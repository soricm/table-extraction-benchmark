# Dataset

Datasets used for Table Extraction (TE) evaluation.

All datasets are published on Hugging Face:
[marijanic/table-extraction-scientific-datasets](https://huggingface.co/datasets/marijanic/table-extraction-scientific-datasets)

---

## Datasets

### PubTables

Subset of PubTables-Test dataset (from PubMed scientific papers), enriched with HTML table ground truth

### Table-arXiv

Dataset synthetically generated from LaTeX source files from arXiv preprints for ground truth generation.
Tables extracted from arXiv LaTeX sources. Bounding boxes are derived from hyperlink anchors injected around `\tabular` environments at compile time, so ground truth is exact (not annotated by hand).

Generated with the scripts in [../scripts/table-arxiv-generate/](../scripts/table-arxiv-generate/README.md).

### Table-BRGM

Dataset manually annotated, domain-specific and comprises French and English geological reports sourced from a selection of BRGM

### ICDAR-2013

Dataset manually corrected from the ICDAR-2013 competition, contains European Union and US Government PDF reports.

---

## Expected directory structure

Each dataset follows the same layout:

```
data/<split>/
├── images/   # per-page JPEG images
├── word/     # per-page word bounding boxes (.json, from pdfalto)
├── html/     # per-table HTML content (.html, from latexml)
├── test/     # Alto XML files from pdfalto
└── pdfs/     # source PDFs
```

Annotation files (Pascal-VOC XML, one per image) live alongside images or in a separate `annotations/` folder depending on the split.
