#!/bin/bash

if [ "$#" -ne 5 ]; then
	echo "Usage: $0 model_name dataset pred_dir evaluation_type save_dir"
	exit 1
fi
model_name=$1
dataset=$2
pred_dir=$3
evaluation_type=$4
save_dir=$5

DATA="/home/msoric/scratch/DATA"


python src/main.py --mode eval --model "$model_name" --data_root_dir "$DATA/$dataset/" --save_dir "$save_dir" \
	--pred_dir "$pred_dir" --td_type $evaluation_type --type 0 --config_file src/detection_config.json 
