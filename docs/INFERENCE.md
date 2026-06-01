# Details on inference

This document describes how to run inference for each of the 15 models benchmarked.
For environment set up and evaluation, see [ENVIRONMENT.md](ENVIRONMENT.md) and [EVALUATION.md](EVALUATION.md).

## Models

### Python libraries: Camelot, PyMuPDF, PDFPlumber, Docling

```bash
./src/inference/run_extractor.sh \
  --model <model> \
  --dataset <dataset> \
  --folder_pdf /path/to/pdfs/ \
  --folder_im  /path/to/images/ \
  --save_dir   /path/to/save/
```

Valid `<model>` values: `camelot`, `pymupdf`, `pdfplumber`, `docling`.

### GROBID

We use the official [GROBID repository](https://github.com/grobidOrg/grobid). Inference runs in two stages: (1) GROBID produces TEI XML, (2) we extract tables from the XML.

**Stage 1 — Generate TEI XML** ([reference](https://github.com/grobidOrg/grobid/blob/master/doc/Grobid-batch.md#processfulltext))

```bash
java -Xmx1024m \
  -Djava.library.path=grobid-home/lib/lin-64:grobid-home/lib/lin-64/jep \
  -jar grobid-core/build/libs/grobid-core-0.8.2-SNAPSHOT-onejar.jar \
  -gH grobid-home \
  -dIn  ./folder_pdf_input/ \
  -dOut ./folder_pdf_output/ \
  -teiCoordinates \
  -exe processFullText \
  -ignoreAssets
```

**Stage 2 — Extract tables from TEI XML**

```bash
python src/inference/external_models/generate_grobid_pred.py \
  --dataset <dataset> \
  --XML_dir /path/to/tei_xml_files/ \
  --im      /path/to/images/ \
  --save_dir /path/to/save/
```

### TATR and XY

```bash
python src/main.py \
  --mode inference \
  --data_root_dir /path/to/data/ \
  --model <model> \
  --type 0 \
  --save_dir /path/to/save/ \
  --data_type detection \
  --config_file src/detection_config.json
```

Valid `<model>` values: `tatr`, `xy`.

### VGT

VGT runs in two stages: a batch inference step, then the standard evaluation entrypoint.

```bash
# Stage 1 — batch inference
python ./inference_batch.py \
  --folder /path/to/data/ \
  --save_dir /path/to/save/

# Stage 2 — convert predictions to the common format
python src/main.py \
  --mode inference \
  --config_file src/detection_config.json \
  --data_root_dir /path/to/data/ \
  --model vgt \
  --type 0 \
  --save_dir /path/to/save/ \
  --pred_dir /path/to/vgt_prediction/prediction_vgt_td.json
```

### TabPedia

Follow the installation and inference instructions in the [TabPedia repository](https://github.com/sakura2233565548/TabPedia).

### MonkeyOCR

Follow the installation and inference instructions in the [MonkeyOCR repository](https://github.com/Yuliang-Liu/MonkeyOCR).

### GOT-OCR 2.0

Follow the installation and inference instructions in the [GOT-OCR 2.0 repository](https://github.com/Ucas-HaoranWei/GOT-OCR2.0).

### Qwen2.5-VL

Qwen2.5-VL runs locally; no API key is required.

```bash
cd src/inference/external_models/
python run_qwen.py \
  --path /path/to/images/ \
  --out  /path/to/save/
```

### GPT-4.1

Requires an [OpenAI API key](https://platform.openai.com/api-keys):

```bash
export OPENAI_API_KEY='YOUR_API_KEY_HERE'
```

Then:

```bash
cd src/inference/external_models/gpt/
python run_gpt.py \
  --image_folder /path/to/images/ \
  --output_file  /path/to/save/file_input.json \
  --name         <dataset>
```

### Gemini 2.5 Pro

Requires a [Google AI Studio API key](https://aistudio.google.com/app/apikey):

```bash
export GEMINI_API_KEY='YOUR_API_KEY_HERE'
```

Then:

```bash
cd src/inference/external_models/gemini/
python run_gemini.py \
  --image_folder /path/to/images/ \
  --output_file  /path/to/save/file_input.json \
  --name         <dataset>
```

### Mathpix

Requires [Mathpix API credentials](https://mathpix.com/) (both an app ID and an app key):

```bash
export MP_ID_KEY='YOUR_MP_ID_KEY_HERE'
export MP_KEY='YOUR_MP_KEY_HERE'
```

Then:

```bash
python src/inference/external_models/run_mathpix.py api \
  --folder-im  ./images \
  --output-dir ./output
```
