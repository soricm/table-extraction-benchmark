#!/bin/bash

# set -euo pipefail
IFS=$'\n\t'

# Configuration
LOG_DIR="/home/msoric/table-extraction-benchmark/table-arxiv-generate/"
SUCCESS_LOG="$LOG_DIR/log_success.txt"
FAILURE_LOG="$LOG_DIR/log_failure.txt"
NO_TAB_LOG="$LOG_DIR/log_no_tab.txt"
NO_DOCCLASS_LOG="$LOG_DIR/log_no_docclass.txt"
NO_HYPERREF_LOG="$LOG_DIR/log_no_hyperref.txt"
MULTIPLE_MAIN_LOG="$LOG_DIR/log_multiple_files.txt"
LATEXML_TIMEOUT_LOG="$LOG_DIR/log_latexmlc_timeout.txt"
IMAGES_LOG="$LOG_DIR/log_images.txt"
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


add_anchor() {
    local file="$1"
    sed -E '
        s/(\\begin\{tabular[^}]*\})/\\anchor\1/g;
        s/(\\end\{tabular[^}]*\})/\1\\anchor/g;
    ' "$file" > "${file}.tmp" && mv "${file}.tmp" "$file"

}

# Input
if [ $# -ne 1 ]; then
    log "Usage: $0 <folder>"
    exit 1
fi

folder="$1"

# Folder
[ -d "$folder" ] || log_and_exit "Invalid directory" "$FAILURE_LOG" "$folder"

# Check if any .tex file contains 'foo'
if ! grep -q 'tabular' "$folder"/*.tex 2>/dev/null; then
    log_and_exit "No 'tabular' in tex files" "$NO_TAB_LOG" "$folder"
fi

# Find files with \documentclass
mapfile -t mainfiles < <(grep -l '\\documentclass' "$folder"/*.tex 2>/dev/null)

if [ ${#mainfiles[@]} -eq 0 ]; then
    log_and_exit "No main file found" "$NO_DOCCLASS_LOG" "$folder"
elif [ ${#mainfiles[@]} -gt 1 ]; then
    log_and_exit "Multiple main files" "$MULTIPLE_MAIN_LOG" "$folder"
fi

# One main file found
log "Main file: ${mainfiles[0]}"
for f in "$folder"/*.tex; do
    add_anchor "$f"
done

awk '/\\documentclass{.*}/ {print; print "\\usepackage[hidelinks]{hyperref}"; next} {print}' "$mainfiles" > temp.tex && mv temp.tex "$mainfiles"
awk '/\\documentclass\[.*\]{.*}/ {print; print "\\usepackage[hidelinks]{hyperref}"; next} {print}' "$mainfiles" > temp.tex && mv temp.tex "$mainfiles"


# Check 'hyperref'
if ! grep -q 'hyperref' "${mainfiles[0]}"; then
    log_and_exit "No 'hyperref' after hyperref addition" "$NO_HYPERREF_LOG" "${mainfiles[0]}"
fi

# Compilation PDF
log "Compiling with pdflatex/latexmk..."
pdf_name="$(basename "$folder")"
pdf_name="${pdf_name//./-}"

cd "$folder"
mv $mainfiles tempAAAAA.tex
echo -e "\\input{/home/msoric/table-extraction-benchmark/table-arxiv-generate/tex/anchor.tex}\n\\input{tempAAAAA.tex}" > $mainfiles
latexmk -f -pdf -silent -interaction=nonstopmode $mainfiles 
wait
[ -f "${mainfiles%.tex}.pdf" ] || log_and_exit "No PDF from latexmk" "$NO_PDF_LOG" "$pdf_name"
mv "${mainfiles%.tex}".pdf "$pdf_name.pdf"

# LATEXMLC
if ! timeout 60s latexmlc $mainfiles --dest=$pdf_name.html 2>/dev/null; then
    log_and_exit "LATEXML timeout" "$LATEXML_TIMEOUT_LOG" "${mainfiles[0]}"
fi

# Succès
echo "'${mainfiles[0]}'" >> "$SUCCESS_LOG"
log "Processing completed successfully."
bash /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/annotate_single.sh "${folder}"
