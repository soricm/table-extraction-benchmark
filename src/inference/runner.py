"""
Copyright (C) 2021 Microsoft Corporation
"""

import os
import json
from typing import Any, Dict, Iterable, Tuple

from tqdm import tqdm

from .cv_models import TATR, XY_TATR, VGT
from .utils import save_json
import yaml

MODEL_REGISTRY = {
    "tatr": TATR,
    "xy": XY_TATR,
    "vgt": VGT,
}


def load_config(config_path: str = "src/inference/config.yaml") -> Dict[str, Any]:
    """Load YAML config used by inference runners.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed YAML as a dict.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def get_model(
    args, modelTD: Any = None, modelTSR: Any = None, postprocessors: Any = None
) -> Tuple[Any, bool]:
    """Instantiate the requested inference wrapper and return (instance, token_mode).

    The function consults `src/inference/config.yaml` for model-specific options.
    """
    config = load_config()
    name = getattr(args, "model", None)
    if name is None:
        raise ValueError("args.model must be set to a supported model name")

    token_mode = True

    # For other models use the registry and pass model-specific params
    ModelClass = MODEL_REGISTRY.get(name)
    if ModelClass is None:
        raise ValueError(f"Unknown model name: {name}")

    model_cfg = config.get("model", {}).get(name, {})
    if name == "tatr":
        out = TATR(
            modelTD,
            modelTSR,
            postprocessors,
            crop_padding=model_cfg.get("crop_padding"),
        )
    elif name == "vgt":
        out = VGT(
            modelTD,
            modelTSR,
            postprocessors,
            getattr(args, "pred_dir", None),
            crop_padding=model_cfg.get("crop_padding"),
        )
    elif name == "xy":
        out = XY_TATR(
            modelTD,
            modelTSR,
            postprocessors,
            crop_padding=model_cfg.get("crop_padding"),
            xy_padd=model_cfg.get("xy_padd"),
            min_gap=model_cfg.get("min_gap"),
        )
    else:
        # Fallback: instantiate with (modelTD, modelTSR, postprocessors)
        out = ModelClass(modelTD, modelTSR, postprocessors)

    return out, token_mode


def get_all_inputs_outputs(data_loader, model: Any) -> Iterable[Tuple[Any, Any]]:
    """Yield (batch, model(batch)) for each batch in data_loader.

    This keeps behaviour identical to the original but makes intent explicit.
    """
    for data in data_loader:
        yield data, model(data)


def get_all_inputs_outputs_2(
    data_loader, model: Any, done: Iterable[str]
) -> Iterable[Tuple[Any, Any]]:
    """Like `get_all_inputs_outputs` but skip items listed in `done`.

    The original implementation attempted to check two name variants; keep a
    simple existence check against the base filename.
    """
    for data in tqdm(data_loader):
        last_page = data[1][-1]
        base = (
            os.path.basename(last_page["img_path"]) if "img_path" in last_page else None
        )
        if base and base in done:
            continue
        yield data, model(data)


def inf_class(args, modelTD, modelTSR, postprocessors, data_loader):
    """Run inference and collect per-image predictions into a JSON file.

    Behaviour mirrors original function but uses clearer loops and guards.
    """
    model, _ = get_model(args, modelTD, modelTSR, postprocessors)
    prediction: Dict[str, Dict[str, Any]] = {}
    save_path = args.save_dir

    for j, (inputs, pred) in tqdm(
        enumerate(get_all_inputs_outputs(data_loader, model))
    ):
        for i, page in enumerate(inputs[1]):
            name = os.path.splitext(os.path.basename(page["img_path"]))[0]
            preds = {"boxes": [], "html": [], "scores": []}

            if args.model in ["tatr", "xy", "vgt"]:
                for t in pred[i]:
                    preds["boxes"].append(t["boxes"])
                    preds["scores"].append(t["scores"])
                    preds["html"].append(t["html"])

            prediction[name + ".jpg"] = preds

    save_json(prediction, os.path.join(save_path, f"predictions_{args.model}.json"))


def inf_batch_retake(
    args, modelTD, modelTSR, postprocessors, data_loader, recent_checkpoint: str
):
    """Run inference but skip images already present in a checkpoint JSON file.

    The `recent_checkpoint` is expected to be a JSON mapping of filename->preds.
    """
    model, token_mode = get_model(args, modelTD, modelTSR, postprocessors)
    prediction: Dict[str, Dict[str, Any]] = {}
    save_path = args.save_dir

    with open(recent_checkpoint, "r") as fp:
        done_map = json.load(fp)
    done = set(done_map.keys())

    for j, (inputs, pred) in enumerate(
        get_all_inputs_outputs_2(data_loader, model, done)
    ):
        for page_idx, page in enumerate(inputs[1]):
            name = os.path.splitext(os.path.basename(page["img_path"]))[0]
            preds = {"boxes": [], "html": [], "scores": []}
            if page_idx < len(pred):
                for t in pred[page_idx]:
                    preds["boxes"].append(t.get("boxes"))
                    preds["scores"].append(t.get("scores"))
                    preds["html"].append(t.get("html"))

            prediction[name + ".jpg"] = preds
            preds = None
        if j % 100 == 0:
            save_json(
                prediction,
                os.path.join(save_path, f"predictions_{args.model}_{j}_retake.json"),
            )

    save_json(
        prediction, os.path.join(save_path, f"predictions_{args.model}_retake.json")
    )


def inference(args, modelTD, modelTSR, postprocessors, data_loader_test):
    if args.type == "0":
        inf_class(args, modelTD, modelTSR, postprocessors, data_loader_test)

    if args.type == "r":
        recent_checkpoint = args.pred_dir
        inf_batch_retake(
            args, modelTD, modelTSR, postprocessors, data_loader_test, recent_checkpoint
        )
