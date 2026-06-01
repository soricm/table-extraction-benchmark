import sys
import torch
from torchvision import transforms
from ..utils import (
    objects_to_crops,
    outputs_to_objects,
    objects_to_structures,
    cells_to_html,
    structure_to_cells,
)

sys.path.append("../../../detr")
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


class TATR(object):
    def __init__(self, det_model, str_model, postprocessors, crop_padding=50):

        self.det_model = det_model
        self.str_model = str_model
        self.postprocessors = postprocessors

        self.det_class_name2idx = {"table": 0, "table rotated": 1, "no object": 2}
        self.det_class_idx2name = {v: k for k, v in self.det_class_name2idx.items()}
        self.det_class_thresholds = detection_class_thresholds

        self.str_class_name2idx = {
            "table": 0,
            "table column": 1,
            "table row": 2,
            "table column header": 3,
            "table projected row header": 4,
            "table spanning cell": 5,
            "no object": 6,
        }
        self.str_class_idx2name = {v: k for k, v in self.str_class_name2idx.items()}
        self.str_class_thresholds = structure_class_thresholds
        self.crop_padding = crop_padding

    @torch.no_grad()
    def __call__(self, data):
        return self.extract(data)

    def detect(self, data):
        out_formats = {}

        # Run input image through the model
        outputs = self.det_model(data[0])

        orig_target_sizes = torch.stack([t["orig_size"] for t in data[1]], dim=0)
        outputs = self.postprocessors["bbox"](outputs, orig_target_sizes)

        # Crop image and tokens for detected table
        out_formats = []
        for t, output in zip(data[1], outputs):
            ## NMS
            result = [
                {"score": a, "labels": b, "bbox": c.tolist()}
                for a, b, c in zip(output["scores"], output["labels"], output["boxes"])
            ]
            nms = postprocess.nms(result)
            Y = {key: [d[key] for d in nms] for key in nms[0]}
            Y["boxes"] = Y.pop("bbox")

            tables_crops = objects_to_crops(
                t["img_path"], t["tokens"], Y, padding=self.crop_padding
            )
            out_formats.append(tables_crops)
        return out_formats

    def recognize(self, img, tokens=None, bbox=None, score=None):
        out_formats = {}

        # Transform the image how the model expects it
        img_tensor = structure_transform(img)

        # Run input image through the model
        outputs = self.str_model([img_tensor.to(torch.device("cpu"))])

        # Post-process detected objects, assign class labels
        objects = outputs_to_objects(outputs, img.size, self.str_class_idx2name)
        # New code
        objects = postprocess.apply_threshold(
            objects, self.det_class_thresholds["table"]
        )

        # Further process the detected objects so they correspond to a consistent table
        tables_structure = objects_to_structures(
            objects, tokens, self.str_class_thresholds
        )

        # Enumerate all table cells: grid cells and spanning cells
        tables_cells = [
            structure_to_cells(structure, tokens)[0] for structure in tables_structure
        ]

        # Convert cells to HTML
        tables_htmls = [cells_to_html(cells, bbox, score) for cells in tables_cells]

        out_formats["boxes"] = bbox
        out_formats["scores"] = score
        out_formats["html"] = tables_htmls

        # for t in tables_htmls:
        #     name = f'/home/msoric/data/brgm-data/temp/{np.random.randint(100)}.html'
        #     with open(name, "w") as file:
        #         file.write(t)

        return out_formats

    @torch.no_grad()
    def extract(self, data):
        detect_out = self.detect(data)
        extracted_tables = []
        for page in detect_out:
            page_pred = []
            for table in page:
                img = table["image"]
                tokens = table["tokens"]
                bbox = table["boxes"]
                score = table["scores"]
                extracted_table = self.recognize(img, tokens, bbox, score)
                # extracted_table['image'] = img
                # extracted_table['tokens'] = tokens

                page_pred.append(extracted_table)
            if not page_pred:
                page_pred = [{"boxes": [], "html": [], "scores": []}]
            extracted_tables.append(page_pred)
        return extracted_tables
