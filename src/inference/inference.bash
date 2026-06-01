#!/bin/bash

if [ "$#" -ne 3 ]; then
	echo "Usage: $0 model_name dataset save_dir"
	exit 1
fi
model_name=$1
dataset=$2
save_dir=$3
DATA="/home/msoric/scratch/DATA"

if [[ "$model_name" == "cam" || "$model_name" == "plum" || "$model_name" == "pymu" || "$model_name" == "doc" ]]; then
	conda init
	conda activate parser
	which python
	export PATH=/home/msoric/miniconda3/envs/parser/bin:$PATH
	which python
	# Get the absolute path to the script's directory
	SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
	# Add project root, scripts, and detr to PYTHONPATH
	export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/detr:$SCRIPT_DIR/scripts:$PYTHONPATH"
	# Run the extractor script
	python library_models/run_te_libraries.py --model "$model_name" --dataset "$dataset" --folder_pdf "$DATA/$dataset/pdfs/" --folder_im "$DATA/$dataset/images/" --save_dir $save_dir

elif [[ "$model_name" == "grobid" ]]; then
	# conda activate /home/msoric/scratch/PDFALTO/
	# export PATH=/home/msoric/miniconda3/envs/parser/bin:$PATH

	cd "$save_dir"
	mkdir -p "grobid_TEI_output/"
	cd ~/code/grobid/
	java -Xmx1024m -Djava.library.path=grobid-home/lib/lin-64:grobid-home/lib/lin-64/jep -jar grobid-core/build/libs/grobid-core-0.8.2-SNAPSHOT-onejar.jar -gH grobid-home -dIn "$DATA/$dataset/pdfs/" -dOut  "$save_dir/grobid_TEI_output/" -teiCoordinates -exe processFullText -ignoreAssets
	
	cd ~/code/table-transformer/src/inference/external_models/
	python generate_grobid_pred.py --dataset "$dataset" --XML_dir "$save_dir/grobid_TEI_output/" --im "$DATA/$dataset/images/" --save_dir $save_dir

elif [[ "$model_name" == "lvlm" ]]; then
	cd external_models/
	conda activate llm
	python pred_lvlm.py --im  "$DATA/$dataset/images/" --save_dir ~/scratch/huggingface/reprod-brgm/llm/

elif [[ "$model_name" == "tatr" || "$model_name" == "xy" ]]; then
	conda activate NEW3
	export PATH=/home/msoric/miniconda3/envs/NEW3/bin:$PATH

	cd ../
	python main.py --mode inference --data_root_dir "$DATA/$dataset/" --model "$model_name" --type 0 --save_dir "$save_dir" --data_type detection --config_file detection_config.json --device cpu 

elif [[ "$model_name" == "vgt" ]]; then
	echo "None"

else
	echo "Unknow model_name."
fi

