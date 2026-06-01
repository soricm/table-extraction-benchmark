import os
import sys
import copy
import torch
from torchvision import transforms
import numpy as np
from PIL import Image
from .model_TATR import TATR
from ..utils import objects_to_crops

# Add project root scripts directory to path for XY_algo
scripts_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts")
)
if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)

# Add DETR directory to path for postprocess
detr_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "detr")
)
if detr_path not in sys.path:
    sys.path.insert(0, detr_path)
from XY_algo import run_xy
import postprocess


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


class XY_TATR:
    def __init__(
        self,
        det_model,
        str_model,
        postprocessors,
        crop_padding=50,
        xy_padd=10,
        min_gap=15,
    ):
        self.model = TATR(det_model, str_model, postprocessors)
        self.postprocessors = postprocessors
        self.crop_padding = crop_padding
        self.xy_padd = xy_padd
        self.min_gap = min_gap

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
                # extracted_table['image'] = img
                # extracted_table['tokens'] = tokens
            if not page_pred:
                page_pred = [{"boxes": [], "html": [], "scores": []}]
            extracted_tables.append(page_pred)
        return extracted_tables

    def detect(self, data):
        xy_padd = self.xy_padd
        out = []
        for t in data[1]:
            img = Image.open(f"{t['img_path']}").convert("RGB")
            image = np.asarray(img.convert("L"))

            boxes = list(run_xy(image, min_gap=self.min_gap))
            # print('xy done', len(boxes))
            if not boxes:
                out.append([])
                continue

            new_img = [
                normalize(
                    img.crop(
                        (
                            left - xy_padd,
                            top - xy_padd,
                            right + xy_padd,
                            bottom + xy_padd,
                        )
                    )
                )
                for (left, top, right, bottom) in boxes
            ]
            # XY-cut output
            # for i, im in enumerate(new_img):
            #     name = f"/home/msoric/data/PubTables-1M/temp/img-{t['img_path'].split('/')[-1][:-4]}_{i}_new.jpg"
            #     save_image(im, name)

            predictions = self.model.det_model(new_img)

            orig_target_sizes = torch.tensor(
                [
                    [bottom - top + 2 * xy_padd, right - left + 2 * xy_padd]
                    for (left, top, right, bottom) in boxes
                ]
            )
            pred_right_size = self.postprocessors["bbox"](
                predictions, orig_target_sizes
            )

            shifted = copy.deepcopy(pred_right_size)
            for i in range(len(shifted)):
                left, top = boxes[i][0] - xy_padd, boxes[i][1] - xy_padd
                shifted[i]["boxes"] += (
                    torch.tensor((left, top)).repeat(1, 15, 2).squeeze()
                )

            # Keep only 2 predictions per boxes
            keep_idx = [s["scores"].sort()[1][-2:] for s in shifted]
            new = []
            for keep, s in zip(keep_idx, shifted):
                new.append({key: s[key][keep] for key in s.keys()})
            # print(new)
            merged_dict = {
                key: torch.tensor([], dtype=torch.int64) for key in new[0].keys()
            }
            # print('merge prediction on same page')
            for d in new:
                for key in merged_dict.keys():
                    merged_dict[key] = torch.cat((merged_dict[key], d[key]))

            # keep = merged_dict['scores']>.05
            # merged_dict = {key: merged_dict[key][keep] for key in merged_dict.keys()}
            # torch.set_printoptions(precision=2, sci_mode=False)
            # print(merged_dict['scores'])
            ## NMS
            result = [
                {"score": a, "labels": b, "bbox": c.tolist()}
                for a, b, c in zip(
                    merged_dict["scores"], merged_dict["labels"], merged_dict["boxes"]
                )
            ]
            nms = postprocess.nms(result)
            if not nms:
                out.append([])
                continue
            Y = {key: [d[key] for d in nms] for key in nms[0]}
            Y["boxes"] = Y.pop("bbox")

            tables_crops = objects_to_crops(
                t["img_path"], t["tokens"], Y, padding=self.crop_padding
            )
            out.append(tables_crops)
        return out
