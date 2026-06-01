#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: $0 <folder>"
    exit 1
fi
# Directory containing the folders
parent_directory="$1"

# Loop over each folder in the parent directory
for folder in "$parent_directory"/*/; do
  if [ -d "$folder" ]; then
    # Execute another script with the folder path as an argument
    cd "${folder%/}"
    bash /home/msoric/table-extraction-benchmark/table-arxiv-generate/tex/compile_tex.sh "${folder%/}"
  fi
done

echo "done"
