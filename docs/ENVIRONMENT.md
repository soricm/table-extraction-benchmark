# Setting environment for each model

This document describes how to set up the environments required to run the models benchmarked. For inference instructions once environments are ready, see [INFERENCE.md](INFERENCE.md).

## Python libraries: Camelot, PyMuPDF, PDFPlumber, Docling

These four libraries share a single environment. Create it once and install all four:

```bash
conda create -n parser python=3.10
conda activate parser
pip install "camelot-py[base]" PyMuPDF pdfplumber docling
```

- For Camelot, follow the [Camelot installation guide](https://github.com/camelot-dev/camelot?tab=readme-ov-file#installation): `pip install "camelot-py"` or with conda or from the source code
- For PyMuPDF, follow the [PyMuPDF installation guide](https://github.com/pymupdf/PyMuPDF?tab=readme-ov-file#installation): `pip install PyMuPDF`
- For PDFPlumber, follow the [PDFPlumber installation guide](https://github.com/jsvine/pdfplumber?tab=readme-ov-file#installation): `pip install pdfplumber`
- For Docling, follow the [Docling installation guide](https://github.com/docling-project/docling?tab=readme-ov-file#installation): `pip install docling`

## GROBID

[GROBID](https://github.com/grobidOrg/grobid/tree/master) is a Java application. We use it in two stages: PDF -> TEI XML (upstream GROBID), then TEI XML -> table predictions (our Python script).

**Stage 1 — GROBID itself**

For Grobid, with the [Grobid repository](https://github.com/grobidOrg/grobid/tree/master).

Follow the [GROBID installation guide](https://github.com/grobidOrg/grobid/blob/master/doc/Install-Grobid.md). In short:

```bash
git clone https://github.com/kermitt2/grobid.git
cd grobid
./gradlew clean install
```

## TATR and XY

```bash
conda env create -f dep/tatr/environment.yml
conda activate tables-te
```

The environment is named `tables-te` and is also used for GROBID Stage 2.

## VGT

Follow the installation instructions in the [VGT repository](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT).

## TabPedia

Follow the installation instructions in the [TabPedia repository](https://github.com/sakura2233565548/TabPedia).

## MonkeyOCR

Follow the installation instructions in the [MonkeyOCR repository](https://github.com/Yuliang-Liu/MonkeyOCR).

## GOT-OCR 2.0

Follow the installation instructions in the [GOT-OCR 2.0 repository](https://github.com/Ucas-HaoranWei/GOT-OCR2.0).

## Qwen2.5-VL

Follow the installation instructions in the [Qwen2.5-VL repository](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct).

## API-based models: GPT-4.1, Gemini 2.5 Pro, Mathpix

These models run via their providers' APIs; only Python clients are installed locally.

```bash
conda create -n api python=3.10
conda activate api
pip install openai google-generativeai requests
```
