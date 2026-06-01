"""
Copyright (C) 2021 Microsoft Corporation
"""

from datetime import datetime
import psutil
import csv
import time
import os
import argparse
import json
import sys
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import table_datasets as TD
from table_datasets import PDFTablesDataset
from evaluation import evaluation
from inference import inference

sys.path.append("../detr")
from engine import evaluate, train_one_epoch
from models import build_model
import util.misc as utils
import datasets.transforms as R


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--type", type=str)
    parser.add_argument("--save_dir", type=str)
    parser.add_argument("--pred_dir", type=str)
    parser.add_argument("--m", type=str, choices=["inf", "eval"])
    parser.add_argument("--td_type", type=str, choices=["bbox", "token"])
    parser.add_argument(
        "--data_root_dir",
        required=True,
        help="Root data directory for images and labels",
    )
    parser.add_argument(
        "--config_file",
        required=True,
        help="Filepath to the config containing the args",
    )
    parser.add_argument("--backbone", default="resnet18", help="Backbone for the model")
    parser.add_argument(
        "--data_type",
        choices=["detection", "structure"],
        default="structure",
        help="toggle between structure recognition and table detection",
    )
    parser.add_argument("--model_load_path", help="The path to trained model")
    parser.add_argument("--model_load_pathSTR", help="The path to trained model")
    parser.add_argument("--load_weights_only", action="store_true")
    parser.add_argument(
        "--model_save_dir",
        help="The output directory for saving model params and checkpoints",
    )
    parser.add_argument(
        "--metrics_save_filepath", help="Filepath to save grits outputs", default=""
    )
    parser.add_argument(
        "--debug_save_dir", help="Filepath to save visualizations", default="debug"
    )
    parser.add_argument(
        "--table_words_dir", help="Folder containg the bboxes of table words"
    )
    parser.add_argument(
        "--mode",
        choices=["inference", "eval"],
        default="train",
        help="Modes: training (train) and evaluation (eval)",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr_drop", type=int)
    parser.add_argument("--lr_gamma", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--checkpoint_freq", default=1, type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--train_max_size", type=int)
    parser.add_argument("--val_max_size", type=int)
    parser.add_argument("--test_max_size", type=int)
    parser.add_argument("--eval_pool_size", type=int, default=1)
    parser.add_argument("--eval_step", type=int, default=1)

    return parser.parse_args()


def get_transform(data_type, image_set):
    if data_type == "structure":
        return TD.get_structure_transform(image_set)
    else:
        return TD.get_detection_transform(image_set)


def get_class_map(data_type):
    if data_type == "structure":
        class_map = {
            "table": 0,
            "table column": 1,
            "table row": 2,
            "table column header": 3,
            "table projected row header": 4,
            "table spanning cell": 5,
            "no object": 6,
        }
    else:
        class_map = {"table": 0, "table rotated": 1, "no object": 2}
    return class_map


def get_data(args):
    """
    Based on the args, retrieves the necessary data to perform training,
    evaluation or GriTS metric evaluation
    """
    # Datasets
    print("loading data")
    class_map = get_class_map(args.data_type)

    if args.mode in ["eval", "inference"]:
        class_map = get_class_map(
            "detect"
        )  # "structure" in order to keep Pascal Detailed, otherwise: for rotated table
        dataset_test = PDFTablesDataset(
            os.path.join(args.data_root_dir, "test"),
            get_transform(args.data_type, "val"),
            do_crop=False,
            max_size=args.test_max_size,
            make_marijan=True,
            include_eval=True,
            image_extension=".jpg",
            xml_fileset="test_filelist.txt",
            class_map=class_map,
        )
        # print(dataset_test[0])
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

        data_loader_test = DataLoader(
            dataset_test,
            2 * args.batch_size,
            sampler=sampler_test,
            drop_last=False,
            collate_fn=utils.collate_fn,
            num_workers=args.num_workers,
        )
        return data_loader_test, dataset_test

    elif args.mode == "grits" or args.mode == "grits-all":
        dataset_test = PDFTablesDataset(
            os.path.join(args.data_root_dir, "test"),
            RandomMaxResize(1000, 1000),
            include_original=True,
            max_size=args.max_test_size,
            make_coco=False,
            image_extension=".jpg",
            xml_fileset="test_filelist.txt",
            class_map=class_map,
        )
        return dataset_test


def get_model(args, device):
    """
    Loads DETR model on to the device specified.
    If a load path is specified, the state dict is updated accordingly.
    """
    model, criterion, postprocessors = build_model(args)
    model.to(device)
    if args.model_load_path:
        print("loading model from checkpoint")
        loaded_state_dict = torch.load(args.model_load_path, map_location=device)
        model_state_dict = model.state_dict()
        pretrained_dict = {
            k: v
            for k, v in loaded_state_dict.items()
            if k in model_state_dict and model_state_dict[k].shape == v.shape
        }
        model_state_dict.update(pretrained_dict)
        model.load_state_dict(model_state_dict, strict=True)

        # Source - https://stackoverflow.com/a
        # Posted by Fábio Perez, modified by community. See post 'Timeline' for change history
        # Retrieved 2026-01-07, License - CC BY-SA 4.0

        # pytorch_total_params = sum(p.numel() for p in model.parameters())
        # print(f"Total parameters in the model: {pytorch_total_params}")

        # Source - https://stackoverflow.com/a
        # Posted by Fábio Perez, modified by community. See post 'Timeline' for change history
        # Retrieved 2026-01-07, License - CC BY-SA 4.0
        # pytorch_total_params = sum(
        #     p.numel() for p in model.parameters() if p.requires_grad
        # )
        # print(f"Total parameters in the model: {pytorch_total_params}")
        # exit()

    return model, criterion, postprocessors


def get_resource_usage():
    """Captures current CPU and Memory footprint."""
    process = psutil.Process(os.getpid())
    return {
        "cpu_util_pct": psutil.cpu_percent(interval=0.1),
        "peak_ram_mb": process.memory_info().rss / (1024 * 1024),
    }


def save_benchmark(model_name, dataset_name, total_time, num_files, usage):
    """Permanently stores results in a CSV file."""
    file_path = "benchmark_results.csv"
    headers = [
        "timestamp",
        "model",
        "dataset",
        "total_time_sec",
        "throughput_fps",
        "peak_ram_mb",
        "cpu_util_pct",
    ]

    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_name,
                "dataset": dataset_name,
                "total_time_sec": round(total_time, 4),
                "throughput_fps": round(num_files / total_time, 2),
                "peak_ram_mb": round(usage["peak_ram_mb"], 2),
                "cpu_util_pct": usage["cpu_util_pct"],
            }
        )


def main():
    cmd_args = get_args().__dict__
    config_args = json.load(open(cmd_args["config_file"], "rb"))
    for key, value in cmd_args.items():
        if not key in config_args or not value is None:
            config_args[key] = value
    # config_args.update(cmd_args)
    args = type("Args", (object,), config_args)
    print("-" * 100)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(args.device)
    model, criterion, postprocessors = get_model(args, device)

    # NOTE Directly import both TD and STR model
    if args.model in ["tatr", "xy", "vgt"]:
        print("loading model")
        det_model_path, str_model_path = args.model_load_path, args.model_load_pathSTR
        det_config_path, str_config_path = (
            "src/detection_config.json",
            "src/structure_config.json",
        )
        with open(det_config_path, "r") as f:
            det_config = json.load(f)
        det_args = type("Args", (object,), det_config)
        det_args.device = args.device
        det_model, _, _ = build_model(det_args)
        print("Detection model initialized.")

        det_model.load_state_dict(
            torch.load(det_model_path, map_location=torch.device(args.device))
        )
        det_model.to(args.device)
        det_model.eval()
        print("Detection model weights loaded.")

        with open(str_config_path, "r") as f:
            str_config = json.load(f)
        str_args = type("Args", (object,), str_config)
        str_args.device = args.device
        str_model, _, _ = build_model(str_args)
        print("Structure model initialized.")

        str_model.load_state_dict(
            torch.load(str_model_path, map_location=torch.device(args.device))
        )
        str_model.to(args.device)
        str_model.eval()
        print("Structure model weights loaded.")
    else:
        det_model, str_model = None, None

    data_loader_test, dataset_test = get_data(args)
    if args.mode == "eval":
        threshold = 0.5
        print("Data imported")
        evaluation(
            args,
            det_model,
            str_model,
            criterion,
            postprocessors,
            data_loader_test,
            dataset_test,
            device,
            threshold,
        )

    if args.mode == "inference":
        t0 = time.perf_counter()
        inference(args, det_model, str_model, postprocessors, data_loader_test)
        t1 = time.perf_counter()
        total_time = t1 - t0
        usage = get_resource_usage()
        save_benchmark(args.model, "BRGM++", total_time, 2003, usage)
        print(f"Benchmark saved. Throughput: {2003/total_time:.2f} files/sec")


if __name__ == "__main__":
    main()
