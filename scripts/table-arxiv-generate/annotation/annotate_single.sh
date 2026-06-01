#!/bin/bash

# set -euo pipefail
IFS=$'\n\t'

# Configuration
LOG_DIR="/backup/marijan/loglog/"
IMAGE_ERR_LOG="$LOG_DIR/log_image_error.txt"
PDFALTO_LOG="$LOG_DIR/log_pdfalto_error.txt"
COPY_ERR_LOG="$LOG_DIR/log_copy_error.txt"
WORDS_ERR_LOG="$LOG_DIR/log_words_error.txt"
GENERATE_ANNOT_LOG="$LOG_DIR/log_script_error.txt"
DONE_LOG="$LOG_DIR/log_done.txt"
NO_PDF_LOG="$LOG_DIR/log_no_pdf.txt"


log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2
}

log_and_exit() {
    local reason="$1"
    local log_file="$2"
    local extra_info="$3"

    log "ERROR: $reason"
    echo "'$extra_info'" >> "$log_file"
    exit 1
}


set -e
# Check for folder argument
if [ -z "$1" ]; then
    echo "Usage: $0 <folder>"
    exit 1
fi
dir="$1"

# Loop through subdirectories
cd $dir
pdf_name="$(basename "$PWD")"
pdf_name="${pdf_name//./-}"
echo 

pdf=$dir/$pdf_name.pdf

if [ -f "$pdf" ]; then
    echo true
    python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/generate_image.py --file_path "$pdf" || log_and_exit "Failed to generate image" "$IMAGE_ERR_LOG" "$pdf"

    xml_output="$dir/$pdf_name/$pdf_name.xml"
    mkdir -p "$dir/$pdf_name"

    pdfalto -outline -annotation -noImage "$pdf" "$xml_output" || log_and_exit "pdfalto failed" "$PDFALTO_LOG" "$pdf"

    cp "$pdf" "$dir/$pdf_name/$pdf_name.pdf" || log_and_exit "Failed to copy PDF" "$COPY_ERR_LOG" "$pdf"

    python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/generate_words.py --XML_dir "$xml_output" || log_and_exit "generate_words.py failed" "$WORDS_ERR_LOG" "$xml_output"

    python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/annotate.py \
        --pdf "$dir/$pdf_name/$pdf_name.pdf" \
        --html "$dir/$pdf_name.html" \
        --im "$dir/$pdf_name/" || log_and_exit "annotate.py failed" "$GENERATE_ANNOT_LOG" "$pdf"

    if [ -d "$dir/$pdf_name" ] && ls "$dir/$pdf_name"/*.html >/dev/null 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] '$pdf'" >> "$DONE_LOG"
        cp "$dir/$pdf_name"/*_viz.jpg   /backup/marijan/data_18_17/viz/    #    /backup/marijan/dataset_new/viz/
        cp "$dir/$pdf_name"/*.jpg       /backup/marijan/data_18_17/images/ #        /backup/marijan/dataset_new/images/
        cp "$dir/$pdf_name"/*.json      /backup/marijan/data_18_17/word/   #    /backup/marijan/dataset_new/word/
        cp "$dir/$pdf_name"/*.xml       /backup/marijan/data_18_17/test/   #    /backup/marijan/dataset_new/test/
        cp "$dir/$pdf_name"/*.html      /backup/marijan/data_18_17/html/   #    /backup/marijan/dataset_new/html/
        cp "$dir/$pdf_name"/*.pdf       /backup/marijan/data_18_17/pdfs/   #    /backup/marijan/dataset_new/pdfs/
    fi
else
    log_and_exit "PDF does not exist" "$NO_PDF_LOG" "$pdf"
fi
