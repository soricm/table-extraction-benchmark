#!/bin/bash

# Check arguments
if [ $# -ne 2 ]; then
    echo "Usage: $0 <input_folder> <destination_folder>"
    exit 1
fi

input_folder="$1"
destination_folder="$2"

# Check input folder
if [ ! -d "$input_folder" ]; then
    echo "Error: Input folder '$input_folder' does not exist."
    exit 1
fi

# Create destination folder if it doesn't exist
mkdir -p "$destination_folder"

# Loop over subfolders ending with '01'
for folder in "$input_folder"/2001; do
    if [ -d "$folder" ]; then
        folder_name=$(basename "$folder")
        echo "Processing $folder_name..."

        # Copy folder
        cp -r "$folder" "$destination_folder/$folder_name"

        # Execute your bash script
        bash /home/msoric/table-extraction-benchmark/table-arxiv-generate/setup/unzip.sh "$destination_folder/$folder_name"
        bash /home/msoric/table-extraction-benchmark/table-arxiv-generate/tex/compile_all.sh "$destination_folder/$folder_name"
    fi
done

echo "All done!"
