#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/detr:$SCRIPT_DIR/scripts:$PYTHONPATH"
python src/inference/library_models/run_te_libraries.py "$@"