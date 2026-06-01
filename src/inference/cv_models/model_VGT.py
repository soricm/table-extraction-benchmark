import os
import sys
import json
import torch
from typing import Dict
from torchvision import transforms
from .model_TATR import TATR
from ..utils import objects_to_crops

detr_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if detr_path not in sys.path:
    sys.path.append(detr_path)

from postprocess import nms


class MaxResize(object):
    def __init__(self, max_size=800):
        self.max_size = max_size

    def __call__(self, image):
        width, height = image.size
        current_max_size = max(width, height)
        scale = self.max_size / current_max_size
        resized_image = image.resize(
            (int(round(scale * width)), int(round(scale * height)))
        )

        return resized_image


normalize = transforms.Compose(
    [
        MaxResize(800),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
structure_class_names = [
    "table",
    "table column",
    "table row",
    "table column header",
    "table projected row header",
    "table spanning cell",
    "no object",
]
structure_class_map = {k: v for v, k in enumerate(structure_class_names)}
structure_class_thresholds = {
    "table": 0.5,
    "table column": 0.5,
    "table row": 0.5,
    "table column header": 0.5,
    "table projected row header": 0.5,
    "table spanning cell": 0.5,
    "no object": 10,
    # "table rotated": .5 # should not be there, for eval_custom
}
detection_class_thresholds = {
    "table": 0.05,  # 0.99 for better result, or 0.95
    "table rotated": 0.05,
    "no object": 10,
}
structure_transform = transforms.Compose(
    [
        MaxResize(1000),
        # transforms.Lambda(lambda x: x.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def apply_nms_to_prediction(pred: Dict) -> Dict:
    """Apply NMS to a single prediction dict and return cleaned dict.

    Expected input format (pred): {
        'boxes': [...], 'scores': [...]
    }

    Returns: {'boxes': [...], 'scores': [...]
    """
    boxes = pred.get("boxes", [])
    scores = pred.get("scores", [])

    # Build list of detection dicts for postprocess.nms
    detections = []
    for s, b in zip(scores, boxes):
        detections.append({"score": s, "labels": 0, "bbox": b})

    if not detections:
        # empty prediction
        out = {"boxes": [], "scores": []}
        return out

    # Run NMS ( expects a list of dicts)
    nmsed = nms(detections)

    if not nmsed:
        # If postprocess returned nothing, return empty structured output
        out = {"boxes": [], "scores": []}
        return out

    # Convert list of dicts back into dict-of-lists
    keys = list(nmsed[0].keys())
    grouped = {k: [d.get(k) for d in nmsed] for k in keys}

    # rename fields to expected output names
    if "bbox" in grouped:
        grouped["boxes"] = grouped.pop("bbox")
    if "score" in grouped:
        grouped["scores"] = grouped.pop("score")
    # drop labels if present
    grouped.pop("labels", None)

    return grouped


class VGT(object):
    def __init__(self, det_model, str_model, postprocessors, path, crop_padding=50):
        self.model = TATR(det_model, str_model, postprocessors)
        self.postprocessors = postprocessors
        self.crop_padding = crop_padding

        with open(path, "rb") as fp:
            self.prediction = json.load(fp)
        print("Applying NMS to loaded predictions...")
        self.prediction = {
            k: apply_nms_to_prediction(v) for k, v in self.prediction.items()
        }
        print(self.prediction[list(self.prediction.keys())[0]])
        self.keys = self.prediction.keys()

    @torch.no_grad()
    def __call__(self, data):
        detect_out = self.detect(data)
        extracted_tables = []
        for page in detect_out:
            page_pred = []
            for table in page:
                img = table["image"]
                tokens = table["tokens"]
                bbox = table["boxes"]
                score = table["scores"]
                extracted_table = self.model.recognize(img, tokens, bbox, score)
                page_pred.append(extracted_table)

            if not page_pred:
                page_pred = [{"boxes": [], "html": [], "scores": []}]
            extracted_tables.append(page_pred)
        return extracted_tables

    def detect(self, data):
        """Retrieve VGT predictions (bbox+score)
        NMS already done"""
        out = []
        # if html:
        #     result = [{"score": s, "labels": 0, "bbox": b, "html": h} for s, b, h in zip(result['scores'], result['boxes'], result['html'])]
        # else:
        #     try:
        #         result = [{"score": s, "labels": 0, "bbox": b} for s, b in zip(result['scores'], result['boxes'])]
        #     except:
        #         print(result)
        #         return {'scores':[], 'boxes':[], 'html':[]}
        # nms = postprocess.nms(result)
        # if not nms:
        #     return result
        # Y = {key: [d[key] for d in nms] for key in nms[0]}
        # Y['boxes'] = Y.pop('bbox')
        # Y['scores'] = Y.pop('score')
        # Y.pop('labels')
        # return Y
        for t in data[1]:
            file = os.path.basename(t["img_path"])
            if file in self.keys:
                Y = self.prediction[file]
                if Y:
                    try:
                        tables_crops = objects_to_crops(
                            t["img_path"],
                            t["tokens"],
                            Y,
                            padding=self.crop_padding,
                            no_label=True,
                        )
                    except Exception as exc:
                        print(exc)
                else:
                    tables_crops = []
            else:
                tables_crops = []

            out.append(tables_crops)
        return out
