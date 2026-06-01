#!/bin/bash

set -e
# Check for folder argument
if [ -z "$1" ]; then
    echo "Usage: $0 <folder>"
    exit 1
fi
base_directory="$1"

# Loop through subdirectories
for dir in "$base_directory"/*/; do
    [ -d "$dir" ] || continue  # Skip if not a directory
    cd $dir
    pdf=$dir/m.pdf
    if [ -f "$pdf" ]; then
        echo "File exists!"
        echo generate_image
        python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/generate_image.py --file_path $pdf
        wait
        echo pdfalto
        pdfalto -outline -annotation -noImage $pdf $dir/m/m.xml
        wait
        cp $dir/m.pdf $dir/m/m.pdf
        echo generate_words
        python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/generate_words.py --XML_dir $dir/m/m.xml
        wait
        echo script
        python /home/msoric/table-extraction-benchmark/table-arxiv-generate/annotation/annotate.py --pdf $dir/m/m.pdf --html $dir/doc1.html --im $dir/m/
        echo "'$pdf'" >> /home/msoric/table-extraction-benchmark/table-arxiv-generate/log_done.txt
    else
        echo "m.pdf does not exist."
        echo "'$pdf'" >> /home/msoric/table-extraction-benchmark/table-arxiv-generate/log_no_pdf.txt
    fi

done
