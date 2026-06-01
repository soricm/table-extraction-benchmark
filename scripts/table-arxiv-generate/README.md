# table-arxiv-generate

Scripts for generating Table Detection (TD) annotations from arXiv LaTeX sources.
Given a folder of `.tex` files, the pipeline compiles the paper into a PDF, extracts table bounding boxes using hyperlink anchors injected around `\tabular` environments, and produces per-page images with Pascal-VOC XML annotations and HTML table content.

All scripts assume they live at:

```
/table-extraction-benchmark/table-arxiv-generate/
```

---

## Folder structure

```
table-arxiv-generate/
├── tex/
│   ├── anchor.tex          # LaTeX macro that wraps \tabular with hyperlink anchors
│   ├── compile_tex.sh      # Compile a single paper folder → PDF + HTML (main pipeline step)
│   └── compile_all.sh      # Loop over all paper folders, calling compile_tex.sh on each
├── setup/
│   ├── unzip.sh            # Extract .tar.gz arXiv archives into per-paper folders
│   └── prepare_folders.sh  # Copy a batch of folders, unzip them, then run compile_all.sh
└── annotation/
    ├── generate_image.py   # Convert PDF pages to JPEG images (via pdf2image)
    ├── generate_words.py   # Extract word bounding boxes from pdfalto XML → per-page JSON
    ├── annotate.py         # Main annotator: match PDF hyperlinks to LaTeX HTML tables,
    │                       #   write Pascal-VOC XML + HTML per table, optionally visualize
    ├── annotate_single.sh  # Run the full annotation step on one compiled paper folder
    ├── annotate_batch.sh   # Older batch version of annotate_single.sh (less robust)
    ├── copy_outputs.sh     # Copy final outputs (images, XML, HTML…) into a dataset folder
    └── xml_to_pascal.py    # Convert pdfalto region XML to Pascal-VOC format (legacy)
```

---

## Pipeline overview

```
arXiv .tar.gz archives
        │
        v
  setup/unzip.sh                 # extract archives → paper folders
        │
        v
  tex/compile_tex.sh  (per folder)
    1. Validate: requires \tabular + \documentclass in .tex files
    2. Inject \anchor macro around every \tabular environment
    3. Add \usepackage[hidelinks]{hyperref} to the main file
    4. Prepend tex/anchor.tex via \input and compile with latexmk → PDF
    5. Generate HTML representation with latexmlc → .html
    6. Call annotation/annotate_single.sh
        │
        v
  annotation/annotate_single.sh  (per folder)
    1. annotation/generate_image.py  → per-page .jpg + size .json
    2. pdfalto                        → Alto XML with word positions
    3. annotation/generate_words.py  → per-page word .json
    4. annotation/annotate.py        → Pascal-VOC .xml + per-table .html + viz .jpg
    5. Copy outputs to dataset directories
```

### Entry points

| Goal                               | Command                                                |
| ---------------------------------- | ------------------------------------------------------ |
| Process one paper folder           | `bash tex/compile_tex.sh <paper_folder>`               |
| Process all folders in a directory | `bash tex/compile_all.sh <parent_dir>`                 |
| Full batch (unzip + compile)       | `bash setup/prepare_folders.sh <input_dir> <dest_dir>` |
| Re-run annotation only             | `bash annotation/annotate_single.sh <paper_folder>`    |

---

## Key files explained

### `tex/anchor.tex`

Defines the `\anchor` LaTeX macro. Each call increments a counter and places a `\hypertarget` / `\hyperlink` pair that becomes a named destination (`table-N-0`) in the compiled PDF. These named destinations are what `annotate.py` reads to locate tables on each page.

### `tex/compile_tex.sh`

The main per-paper script. Checks for valid `.tex` content, patches the source in-place (anchor injection + hyperref), compiles with `latexmk`, generates an HTML mirror with `latexmlc`, and hands off to `annotate_single.sh`. Logs successes and failures to the root log directory.

### `annotation/annotate.py`

Core annotation logic (`AnnotationGenerator` class):

- Opens the PDF with PyMuPDF (`fitz`) and collects all `table-N` named link destinations → page number + bounding box in points.
- Parses the latexml HTML with BeautifulSoup to extract each `<figure class="ltx_table">` → clean HTML string.
- Matches the two by table ID, converts point coordinates to pixel coordinates using the pre-computed image sizes, and writes Pascal-VOC XML and per-table HTML files.
- Optionally renders a visualization overlay (blue rectangles on the page image).

### `annotation/generate_image.py`

Converts each page of a PDF to a fixed-size JPEG (771x1000 px) and saves a `*_size.json` sidecar with the actual pixel dimensions — used later for coordinate scaling.

### `annotation/generate_words.py`

Reads the Alto XML produced by `pdfalto` and the `*_size.json` sidecar, then writes one `*_N_words.json` per page containing word bounding boxes scaled to pixel coordinates.
