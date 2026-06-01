"""
Copyright (C) 2021 Microsoft Corporation
"""

from dataclasses import dataclass
from typing import List, Optional
import sys
import os
import logging

from tqdm import tqdm
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment

from inference import save_json
from .metrics.grits import evaluate_TE_GriTS
from .metrics.teds import evaluate_TE_TEDS
from .utils import (
    get_model,
    box_cxcywh_to_xyxy,
    tokenize_html,
    ngram_score,
    NO_SCORE_MODELS,
)

# `postprocess` lives in the sibling `detr/` folder (project root). The original
# code appends to sys.path so keep that behaviour to remain safe in current layout.
sys.path.append("../../detr")
import postprocess  # noqa: E402  (import placed after sys.path adjustment to locate module)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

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


def get_all_inputs_outputs(data_loader, model):
    """Generate input-output pairs from model predictions.

    Args:
        data_loader: DataLoader yielding batches of data
        model: Model to run inference with

    Yields:
        tuple[Any, Any]: (input_batch, model_predictions)
    """
    for data in tqdm(data_loader):
        yield data, model(data)


def eval_score(args, modelTD, modelTSR, postprocessors, data_loader):
    """Evaluate model when predictions include scores.

    This wraps model inference, accumulates ground truth and predictions, and
    periodically saves intermediate results.
    """
    model, score = get_model(args, modelTD, modelTSR, postprocessors)
    save_dir = args.save_dir
    token = args.td_type == "token"

    evaluator = Evaluator(token=token, score=score, model_name=args.model)

    for j, (inputs, pred) in tqdm(
        enumerate(get_all_inputs_outputs(data_loader, model))
    ):
        gt = []
        for page in inputs[1]:
            boxes = page["boxes"]
            if isinstance(boxes, torch.Tensor) and boxes.numel() != 0:
                boxes = box_cxcywh_to_xyxy(boxes) * page["orig_size"].flip(0).repeat(2)
                boxes = boxes.cpu()
            else:
                boxes = []

            gt.append(
                {
                    "boxes": boxes,
                    "html": page["html"],
                    "name": os.path.basename(page["img_path"]),
                }
            )

        evaluator.batch_process(pred, gt)
        if j % 500 == 0 and j > 0:
            evaluator.save(
                os.path.join(save_dir, f"results_{args.model}_{j}_{args.td_type}.json")
            )

    evaluator.save(
        os.path.join(save_dir, f"results_{args.model}_final_{args.td_type}.json")
    )
    print(evaluator)


def eval_wo_score(args, modelTD, modelTSR, postprocessors, data_loader):
    """Evaluate model when predictions do not include scores.

    Similar to `eval_score` but expects no per-prediction confidence score.
    """
    model, score = get_model(args, modelTD, modelTSR, postprocessors)
    save_dir = args.save_dir
    token: bool = args.td_type == "token"
    evaluator: Evaluator = Evaluator(token=token, score=score, model_name=args.model)

    for j, (inputs, pred) in tqdm(
        enumerate(get_all_inputs_outputs(data_loader, model))
    ):
        gt = []
        for page in inputs[1]:
            boxes = page["boxes"]
            if isinstance(boxes, torch.Tensor) and boxes.numel() != 0:
                boxes = box_cxcywh_to_xyxy(boxes) * page["orig_size"].flip(0).repeat(2)
                boxes = boxes.cpu()
            else:
                boxes = []

            gt.append(
                {
                    "boxes": boxes,
                    "html": page["html"],
                    "name": os.path.basename(page["img_path"]),
                }
            )

        evaluator.batch_process(pred, gt)
        if j % 500 == 0 and j > 0:
            evaluator.save(
                os.path.join(save_dir, f"results_{args.model}_{j}_{args.td_type}.json")
            )

    evaluator.save(
        os.path.join(save_dir, f"results_{args.model}_final_{args.td_type}.json")
    )
    print(evaluator)


def evaluation(
    args,
    model,
    modelTSR,
    criterion,
    postprocessors,
    data_loader_test,
    dataset_test,
    device,
    threshold,
):
    """
    Use this function to do custom evaluation. Default implementation runs it on
    the test set.
    """

    # Eval model
    if args.type == "0":
        if args.model in NO_SCORE_MODELS:
            eval_wo_score(args, model, modelTSR, postprocessors, data_loader_test)
        else:
            eval_score(args, model, modelTSR, postprocessors, data_loader_test)


@dataclass
class EvaluationMetrics:
    """Container for evaluation curves (precision/recall/F).

    This wraps the arrays produced by pr_score/pr_noscore into a small
    object with convenience helpers for summaries.
    """

    precision: np.ndarray
    recall: np.ndarray
    f_score: np.ndarray

    @classmethod
    def from_pr(cls, pr_dict: dict) -> "EvaluationMetrics":
        """Create from a pr_*() output dictionary (uses Precision/Recall/F keys)."""
        return cls(
            precision=np.asarray(pr_dict.get("Precision", [])),
            recall=np.asarray(pr_dict.get("Recall", [])),
            f_score=np.asarray(pr_dict.get("F", [])),
        )

    def summary(self) -> dict:
        """Return the last (final) point as a small summary dict."""
        if len(self.precision) == 0:
            return {"precision": 0.0, "recall": 0.0, "f_score": 0.0}
        return {
            "precision": float(self.precision[-1]),
            "recall": float(self.recall[-1]),
            "f_score": float(self.f_score[-1]),
        }


@dataclass
class PredictionGroundTruthPair:
    pred_boxes: torch.Tensor
    gt_boxes: torch.Tensor
    pred_html: list[str]
    gt_html: list[str]
    img_name: str
    scores: torch.Tensor = torch.empty((0,))


@dataclass
class RankEntry:
    """Structured representation of a single ranked prediction used in
    evaluation ranking lists.

    Fields mirror the legacy list format used throughout the evaluator but
    expose names for readability and safer refactors.
    """

    score: Optional[float] = None
    iou: float = 0.0
    top: float = 0.0
    con: float = 0.0
    teds: float = 0.0
    idx_pred: int = 0
    img_name: str = ""

    def to_list(self) -> list:
        """Return the legacy list representation expected by downstream
        processing (pr_score/pr_noscore). This preserves backward
        compatibility while keeping code using named attributes.
        """
        if self.score is None:
            return [
                self.iou,
                self.top,
                self.con,
                self.teds,
                self.idx_pred,
                self.img_name,
            ]
        return [
            self.score,
            self.iou,
            self.top,
            self.con,
            self.teds,
            self.idx_pred,
            self.img_name,
        ]


class _ModeBase:
    """Base class for token vs box processing modes.

    Subclasses provide a consistent API for unpacking a PredictionGroundTruthPair
    into the values required by the main processing loops, and for computing
    the cost matrix or jaccard index.
    """

    def __init__(self, evaluator: "Evaluator"):
        self.evaluator = evaluator

    @property
    def is_token(self) -> bool:
        pass

    def unpack_pair(self, pair: PredictionGroundTruthPair):
        """Return (pred, gt, scores, html_pred) in the shape expected by
        the downstream processing."""
        pass

    def compute_C(self, pred, gt) -> np.ndarray:
        pass

    def get_jaccard_index(self, pred, gt, C: np.ndarray, i: int, j: int) -> float:
        pass


class TokenMode(_ModeBase):
    @property
    def is_token(self) -> bool:
        return True

    def unpack_pair(self, pair: PredictionGroundTruthPair):
        # in token mode predictions are lists of html strings
        pred, gt, scores = pair.pred_html, pair.gt_html, pair.scores
        html_pred = pair.pred_html
        return pred, gt, scores, html_pred

    def compute_C(self, pred, gt) -> np.ndarray:
        return self.evaluator.compute_C_token(pred, gt)

    def get_jaccard_index(self, pred, gt, C: np.ndarray, i: int, j: int) -> float:
        return self.evaluator.get_jaccard_index_token(pred, gt, C, i, j)


class BoxMode(_ModeBase):
    @property
    def is_token(self) -> bool:
        return False

    def unpack_pair(self, pair: PredictionGroundTruthPair):
        pred = self.evaluator._to_tensor(pair.pred_boxes)
        gt = self.evaluator._to_tensor(pair.gt_boxes)
        scores = pair.scores
        # html predictions are still in pair.pred_html
        html_pred = pair.pred_html
        pred = self.evaluator._ensure_2d(pred)
        return pred, gt, scores, html_pred

    def compute_C(self, pred, gt) -> np.ndarray:
        return self.evaluator.compute_C_no_token(pred, gt)

    def get_jaccard_index(self, pred, gt, C: np.ndarray, i: int, j: int) -> float:
        return self.evaluator.get_jaccard_index_no_token(pred, gt, C, i, j)


class Evaluator:
    """Collect predictions, match them to ground-truths and compute metrics.

    This class centralises the logic used by the evaluation pipeline. It
    normalises incoming prediction/ground-truth containers to PyTorch tensors
    (detaching them from potential computation graphs), performs matching
    (Hungarian), and computes textual/table metrics (GriTS/TEDS).
    """

    def __init__(self, token: bool, score: bool, model_name: str):
        self.token: bool = token
        self.score: bool = score
        # List of RankEntry objects (structured replacements for legacy lists)
        self.rank: List[RankEntry] = []
        self.model_name: str = model_name
        self.ground_truths: int = 0

        # Choose behaviour at construction for a small speed-up and clarity
        self.get_pred_gt: callable = (
            self.get_pred_gt_score if self.score else self.get_pred_gt_no_score
        )
        self.batch_process: callable = (
            self.batch_process_score if self.score else self.batch_process_no_score
        )
        self.pr: callable = self.pr_score if self.score else self.pr_noscore

        # Centralise token/box branching into a mode object to keep the
        # processing logic cleaner. Mode exposes unpack, compute_C and
        # get_jaccard_index methods.
        self.mode = TokenMode(self) if self.token else BoxMode(self)
        self.compute_C: callable = self.mode.compute_C
        self.get_jaccard_index: callable = self.mode.get_jaccard_index

    # -- Helpers ---------------------------------------------------------
    def _to_tensor(self, x):
        """Safely convert lists/numpy arrays/tensors to a detached tensor.

        Returns an empty 1-D tensor for empty inputs. Always returns a
        clone-detached tensor to avoid inadvertent in-place modifications or
        autograd links.
        """
        if isinstance(x, torch.Tensor):
            return x.clone().detach()
        if x is None:
            return torch.empty((0,))
        # Guard: if it's an empty list/array, return empty tensor
        if isinstance(x, (list, tuple)) and len(x) == 0:
            return torch.empty((0,))
        return torch.as_tensor(x).clone().detach()

    def _ensure_2d(self, t: torch.Tensor) -> torch.Tensor:
        """Ensure tensor has shape (N, M); if 1-D reshape to (1, -1)."""
        if t.dim() == 1:
            return t.view(1, -1)
        return t

    def _safe_to_scalar(self, x) -> float:
        """Safely convert tensor/scalar to Python float.

        Handles various input types:
        - Single-element tensors: extract with .item()
        - Multi-element tensors: take first element
        - numpy scalars: convert to float
        - Python scalars: return as-is
        - None: return None
        """
        if x is None:
            return 0.0
        if isinstance(x, torch.Tensor):
            if x.numel() == 0:
                return 0.0
            return float(x.flatten()[0].item())
        if isinstance(x, (int, float, np.number)):
            return float(x)
        return 0.0

    def _pair_from_dicts(self, Y_hat: dict, Y: dict) -> PredictionGroundTruthPair:
        """Construct a PredictionGroundTruthPair from raw Y_hat/Y dicts.

        Uses the configured get_pred_gt helper so that token/score modes are
        honoured when converting.
        """
        try:
            pred, gt, scores, html_pred = self.get_pred_gt(Y_hat, Y)
        except Exception:
            # Fallback: convert directly from dicts
            pred = Y_hat.get("boxes", [])
            gt = Y.get("boxes", [])
            scores = Y_hat.get("scores", torch.empty((0,)))
            html_pred = Y_hat.get("html", [])

        return PredictionGroundTruthPair(
            pred_boxes=pred,
            gt_boxes=gt,
            pred_html=html_pred,
            gt_html=Y.get("html", []),
            img_name=Y.get("name", ""),
            scores=scores,
        )

    def batch_process_score(self, pred: list, targ: list) -> None:
        for Y_hat, Y in zip(pred, targ):
            # Build a typed pair for easier access in process()
            pair: PredictionGroundTruthPair = self._pair_from_dicts(Y_hat, Y)
            self.process(pair)

    def batch_process_no_score(self, pred: list, targ: list) -> None:
        for Y_hat, Y in zip(pred, targ):
            pair: PredictionGroundTruthPair = self._pair_from_dicts(Y_hat, Y)
            self.process_noscore(pair)

    def process_noscore(self, pair: PredictionGroundTruthPair) -> None:
        """Process a prediction-target pair without confidence scores.

        Handles both token and box-based predictions, computing metrics and
        updating rank list. Uses Hungarian matching to align predictions with
        ground truth.

        Args:
            pair: PredictionGroundTruthPair with pred/gt fields filled
        """
        self.ground_truths += len(pair.gt_html)
        # Use the mode abstraction to unpack the pair and perform the
        # token/box-specific pre-checks in one place.
        pred, gt, _, html_pred = self.mode.unpack_pair(pair)
        if self.mode.is_token:
            if not pred:
                return
        else:
            if pred.numel() == 0:
                return

        if len(gt) == 0:
            for i in range(len(pred)):
                self._append_rank(
                    RankEntry(
                        score=None,
                        iou=0.0,
                        top=0.0,
                        con=0.0,
                        teds=0.0,
                        idx_pred=i,
                        img_name=pair.img_name,
                    )
                )
            return

        C = self.compute_C(pred, gt)
        if len(C) == 0:
            return
        I, J = linear_sum_assignment(C, maximize=True)
        I_opp = [i for i in range(len(pred)) if i not in I]
        for i, j in zip(I, J):
            u = self.get_jaccard_index(pred, gt, C, i, j)
            try:
                html_gt_ = pair.gt_html[j]
            except IndexError:
                logger.exception(
                    "IndexError: j=%d out of range for pair.gt_html with length %d",
                    j,
                    pair.gt_html,
                    pair.img_name,
                )
                # exit()
            if len(pred[i]) > 0:
                # choose html from the unpacked html_pred or follow the
                # model-specific conventions preserved from the previous
                # implementation
                if self.model_name in [
                    "grobid",
                    "cam",
                    "doc",
                    "pedia",
                    "gemini",
                    "gpt",
                    "qwen",
                    "got",
                    "monkey",
                ]:
                    if i >= len(html_pred):
                        logger.error(
                            "IndexError: i=%d out of range for html_pred with length %d",
                            i,
                            len(html_pred),
                        )
                        print(pair.img_name)
                        self._append_rank(
                            RankEntry(
                                score=None,
                                iou=u,
                                top=0.0,
                                con=0.0,
                                teds=0.0,
                                idx_pred=i,
                                img_name=pair.img_name,
                            )
                        )
                        continue
                    html = html_pred[i]
                elif self.model_name in ["plum", "pymu", "doc"]:
                    html = html_pred[i][0]
                try:
                    metrics_Gri = evaluate_TE_GriTS(html, html_gt_)
                    metrics_TEDS = evaluate_TE_TEDS(html, html_gt_)
                    # metrics_Gri = {"grits_top_norm": 0.0, "grits_con_norm": 0.0}
                    # metrics_TEDS = {"teds_norm": 0.0}
                    self._append_rank(
                        RankEntry(
                            score=None,
                            iou=u,
                            top=metrics_Gri["grits_top_norm"],
                            con=metrics_Gri["grits_con_norm"],
                            teds=metrics_TEDS["teds_norm"],
                            idx_pred=i,
                            img_name=pair.img_name,
                        )
                    )
                except Exception:
                    logger.exception(html, html_gt_)
                    logger.exception(
                        "Failed to evaluate TE metrics for image %s",
                        pair.img_name,
                        html,
                        html_gt_,
                    )
                    self._append_rank(
                        RankEntry(
                            score=None,
                            iou=u,
                            top=0.0,
                            con=0.0,
                            teds=0.0,
                            idx_pred=i,
                            img_name=pair.img_name,
                        )
                    )
                    # return
        for k in I_opp:
            self._append_rank(
                RankEntry(
                    score=None,
                    iou=0.0,
                    top=0.0,
                    con=0.0,
                    teds=0.0,
                    idx_pred=k,
                    img_name=pair.img_name,
                )
            )

    def get_pred_gt_score(self, Y_hat: dict, Y: dict) -> tuple[list, list, list, list]:
        if not self.mode.is_token:
            # Y_hat = {key: [d[key] for d in Y_hat] for key in Y_hat[0]}
            # Convert inputs to tensors in a safe, consistent manner.
            pred = self._to_tensor(Y_hat.get("boxes", []))
            gt = self._to_tensor(Y.get("boxes", []))
            scores = self._to_tensor(Y_hat.get("scores", []))
            html_pred = Y_hat["html"]
            assert len(pred) == len(html_pred) == len(scores)
            self.ground_truths += len(Y["html"])
            return pred, gt, scores, html_pred
        else:
            # Token-mode: keep html lists and convert scores safely.
            pred, gt = Y_hat["html"], Y["html"]
            scores = self._to_tensor(Y_hat.get("scores", []))
            html_pred = Y_hat["html"]
            self.ground_truths += len(Y["html"])
            return pred, gt, scores, html_pred

    def get_pred_gt_no_score(
        self, Y_hat: dict, Y: dict
    ) -> tuple[list, list, list, list]:
        pred = self._to_tensor(Y_hat.get("boxes", []))
        gt = self._to_tensor(Y.get("boxes", []))
        html_pred_conf = Y_hat.get("html", [])
        scores = torch.empty((0,))
        pred = self._ensure_2d(pred)
        return pred, gt, scores, html_pred_conf

    def compute_C_token(self, pred: list, gt: list) -> np.ndarray:
        """Compute cost matrix for token-based predictions using n-gram scores.

        Args:
            pred: List of predicted HTML strings
            gt: List of ground truth HTML strings

        Returns:
            np.ndarray: Cost matrix with shape (len(pred), len(gt))
        """
        list_token_gt: list[list[str]] = [tokenize_html(t) for t in gt]
        list_token_pred: list[list[str]] = [tokenize_html(p) for p in pred]
        return np.array(
            [[ngram_score(t, p) for t in list_token_gt] for p in list_token_pred]
        )

    def compute_C_no_token(self, pred: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
        """Compute cost matrix for box-based predictions using IoU scores.

        Args:
            pred: Tensor of predicted bounding boxes
            gt: Tensor of ground truth bounding boxes

        Returns:
            np.ndarray: Cost matrix with shape (len(pred), len(gt))
        """
        return np.array(
            [[postprocess.iou(t.tolist(), p.tolist()) for t in gt] for p in pred]
        )

    def get_jaccard_index_token(self, pred, gt, C: np.ndarray, i: int, j: int) -> float:
        u: float = C[i, j]
        return u

    def get_jaccard_index_no_token(
        self, pred, gt, C: np.ndarray, i: int, j: int
    ) -> float:
        u: float = postprocess.iou(pred[i].tolist(), gt[j].tolist())
        return u

    def process(self, pair: PredictionGroundTruthPair) -> None:
        """Process a prediction-target pair with confidence scores.

        Accepts a PredictionGroundTruthPair for easy access to pred/gt
        components regardless of token vs bbox modes.
        """
        # Unpack pair via the mode abstraction (token vs box behaviour
        # is encapsulated in the mode object).
        pred, gt, scores, html_pred = self.mode.unpack_pair(pair)
        if self.mode.is_token:
            if not pred:
                return
        else:
            if pred.numel() == 0:
                return

        # Case where there are no ground-truths: all predictions are false
        if len(gt) == 0:
            for i in range(len(pred)):
                self._append_rank(
                    RankEntry(
                        score=(
                            self._safe_to_scalar(scores[i])
                            if hasattr(scores, "__len__") and len(scores) > i
                            else 0
                        ),
                        iou=0.0,
                        top=0.0,
                        con=0.0,
                        teds=0.0,
                        idx_pred=i,
                        img_name=pair.img_name,
                    )
                )
            return

        C: list[list[float]] = self.compute_C(pred, gt)
        # NOTE maximize for token and minimize for bbox
        I, J = linear_sum_assignment(C, maximize=True)
        I_opp: list[int] = [i for i in range(len(pred)) if i not in I]
        for i, j in zip(I, J):
            u: float = self.get_jaccard_index(pred, gt, C, i, j)

            html_gt_: str = pair.gt_html[j]
            if html_pred[i] is None:
                print(f"Warning: html_pred[{i}] is None, skipping...")
                print(f"{pair.img_name=}")
                continue
            if len(html_pred[i]) > 0:
                if self.model_name == "monkey":
                    html: str = html_pred[i]
                else:
                    html: str = html_pred[i][0]
                try:
                    metrics_Gri = evaluate_TE_GriTS(html, html_gt_)
                    metrics_TEDS = evaluate_TE_TEDS(html, html_gt_)
                    self._append_rank(
                        RankEntry(
                            score=(
                                self._safe_to_scalar(scores[i])
                                if hasattr(scores, "__len__") and len(scores) > i
                                else 0
                            ),
                            iou=u,
                            top=metrics_Gri["grits_top_norm"],
                            con=metrics_Gri["grits_con_norm"],
                            teds=metrics_TEDS["teds_norm"],
                            idx_pred=i,
                            img_name=pair.img_name,
                        )
                    )

                except Exception:
                    logger.exception(
                        "Failed to evaluate TE metrics for image %s", pair.img_name
                    )
                    self._append_rank(
                        RankEntry(
                            score=(
                                self._safe_to_scalar(scores[i])
                                if hasattr(scores, "__len__") and len(scores) > i
                                else 0
                            ),
                            iou=u,
                            top=0.0,
                            con=0.0,
                            teds=0.0,
                            idx_pred=i,
                            img_name=pair.img_name,
                        )
                    )

        for k in I_opp:
            if scores[k] is None:
                continue
            try:
                self._append_rank(
                    RankEntry(
                        score=(
                            self._safe_to_scalar(scores[k])
                            if hasattr(scores, "__len__") and len(scores) > k
                            else 0
                        ),
                        iou=0.0,
                        top=0.0,
                        con=0.0,
                        teds=0.0,
                        idx_pred=k,
                        img_name=pair.img_name,
                    )
                )
            except Exception as e:
                print(pair.img_name)
                logger.exception(
                    "Failed to append ranking entry for image %s", pair.img_name
                )

    def pr_score(self) -> dict:
        """Compute precision-recall metrics for predictions with confidence scores.

        Returns:
            dict: Metrics including precision, recall, F-scores and GriTS/TEDS norms
        """
        # If there are no collected rankings return minimal structure
        if not self.rank:
            return {"all": {}, "ground_truths": self.ground_truths}

        ground_truths: int = self.ground_truths
        # Convert structured RankEntry objects to legacy list format and sort
        rank_lists = [r.to_list() for r in self.rank]
        predictions_all = np.array(sorted(rank_lists, key=lambda x: x[0], reverse=True))
        all = {
            name: pred
            for name, pred in zip(
                ["score", "iou", "top", "con", "teds", "idx_pred"],
                predictions_all[:, :-1].astype("float").T,
            )
        }
        all = all | {"img_name": predictions_all[:, -1:].T}
        predictions = predictions_all[:, :-2].astype("float")
        TP50 = predictions[:, 1] >= 0.5

        # Compute cumulative sums of TP and FP
        tp_cumsum = np.cumsum(TP50, 0)
        fp_cumsum = np.cumsum(~TP50, 0)
        J2 = np.cumsum(predictions[:, 1] ** 2)

        J5 = np.cumsum(4 / 3 * (predictions[:, 1] ** 2 - 1 / 4) * TP50)
        n = np.array(range(1, len(predictions) + 1))
        denom = tp_cumsum + fp_cumsum + 1e-10
        precision = tp_cumsum / denom

        # Guard against division by zero when there are zero ground-truths.
        if ground_truths > 0:
            recall = tp_cumsum / ground_truths
            ERecall = J2 / ground_truths
            ERecall5 = J5 / ground_truths
            F = 2 * tp_cumsum / (ground_truths + tp_cumsum + fp_cumsum)
            EF = 2 * J2 / (ground_truths + tp_cumsum + fp_cumsum)
            EF5 = 2 * J5 / (ground_truths + tp_cumsum + fp_cumsum)
        else:
            # No ground-truths: return zeros to avoid NaNs and warnings
            recall = np.zeros_like(tp_cumsum, dtype=float)
            ERecall = np.zeros_like(J2, dtype=float)
            ERecall5 = np.zeros_like(J5, dtype=float)
            F = np.zeros_like(tp_cumsum, dtype=float)
            EF = np.zeros_like(J2, dtype=float)
            EF5 = np.zeros_like(J5, dtype=float)

        total = {
            "Precision": precision,
            "Recall": recall,
            "F": F,
            "EPrecision": J2 / denom,
            "ERecall": ERecall,
            "EF": EF,
            "EPrecision5": J5 / denom,
            "ERecall5": ERecall5,
            "EF5": EF5,
            "grits_top_norm": np.cumsum(np.abs(predictions[:, 2]), 0) / n,
            "grits_con_norm": np.cumsum(np.abs(predictions[:, 3]), 0) / n,
            "teds_norm": np.cumsum(np.abs(predictions[:, 4]), 0) / n,
            "all": all,
            "ground_truths": ground_truths,
        }

        return total

    def pr_noscore(self) -> dict:
        # If there are no collected rankings return minimal structure
        if not self.rank:
            return {"all": {}, "ground_truths": self.ground_truths}

        ground_truths = self.ground_truths
        # Convert structured RankEntry objects to legacy list format and sort
        rank_lists = [r.to_list() for r in self.rank]
        predictions_all = np.array(sorted(rank_lists, key=lambda x: x[0], reverse=True))
        all = {
            name: pred
            for name, pred in zip(
                ["iou", "top", "con", "teds", "idx_pred"],
                predictions_all[:, :-1].astype("float").T,
            )
        }
        all = all | {"img_name": predictions_all[:, -1:].T}

        predictions = predictions_all[:, :-2].astype("float")
        TP50 = predictions[:, 0] >= 0.5

        # Compute cumulative sums of TP and FP
        tp_cumsum = np.sum(TP50, 0)
        fp_cumsum = np.sum(~TP50, 0)
        J2 = np.sum(predictions[:, 0] ** 2)
        J5 = np.sum(4 / 3 * (predictions[:, 0] ** 2 - 1 / 4) * TP50)
        n = len(predictions)

        denom = tp_cumsum + fp_cumsum + 1e-10
        precision = tp_cumsum / denom

        if ground_truths > 0:
            recall = tp_cumsum / ground_truths
            ERecall = J2 / ground_truths
            ERecall5 = J5 / ground_truths
            F = 2 * tp_cumsum / (ground_truths + tp_cumsum + fp_cumsum)
            EF = 2 * J2 / (ground_truths + tp_cumsum + fp_cumsum)
            EF5 = 2 * J5 / (ground_truths + tp_cumsum + fp_cumsum)
        else:
            recall = 0.0
            ERecall = 0.0
            ERecall5 = 0.0
            F = 0.0
            EF = 0.0
            EF5 = 0.0

        total = {
            "Precision": precision,
            "Recall": recall,
            "F": F,
            "EPrecision": J2 / denom,
            "ERecall": ERecall,
            "EF": EF,
            "EPrecision5": J5 / denom,
            "ERecall5": ERecall5,
            "EF5": EF5,
            "grits_top_norm": np.sum(predictions[:, 1], 0) / n,
            "grits_con_norm": np.sum(predictions[:, 2], 0) / n,
            "teds_norm": np.sum(predictions[:, 3], 0) / n,
            "all": all,
            "ground_truths": ground_truths,
        }

        return total

    def _append_rank(self, entry: RankEntry) -> None:
        self.rank.append(entry)

    def get_metrics(self) -> EvaluationMetrics:
        """Compute evaluation metrics and return an EvaluationMetrics object."""
        pr = self.pr()
        return EvaluationMetrics.from_pr(pr)

    def save(self, path: str) -> None:
        result = self.pr()
        save_json(result, path)

    def __str__(self):
        """Display a formatted summary of evaluation metrics in a table-like style.

        Returns:
            str: A multi-line string with formatted evaluation metrics and separators.
        """
        result = self.pr()
        if not self.rank:
            return "No predictions to evaluate."
        if self.score:
            metrics = {
                "Ground truths": result["ground_truths"],
                "Precision": result["Precision"][-1],
                "Recall": result["Recall"][-1],
                "F-score": result["F"][-1],
                "EPrecision": result["EPrecision"][-1],
                "ERecall": result["ERecall"][-1],
                "EF-score": result["EF"][-1],
                "EPrecision5": result["EPrecision5"][-1],
                "ERecall5": result["ERecall5"][-1],
                "EF5-score": result["EF5"][-1],
                "GriTS_Top": result["grits_top_norm"][-1],
                "GriTS_Con": result["grits_con_norm"][-1],
                "TEDS": result["teds_norm"][-1],
            }
        else:
            metrics = {
                "Ground truths": result["ground_truths"],
                "Precision": result["Precision"],
                "Recall": result["Recall"],
                "F-score": result["F"],
                "EPrecision": result["EPrecision"],
                "ERecall": result["ERecall"],
                "EF-score": result["EF"],
                "EPrecision5": result["EPrecision5"],
                "ERecall5": result["ERecall5"],
                "EF5-score": result["EF5"],
                "GriTS_Top": result["grits_top_norm"],
                "GriTS_Con": result["grits_con_norm"],
                "TEDS": result["teds_norm"],
            }
        # Calculate the maximum key length for alignment
        max_key_length = max(len(key) for key in metrics.keys())

        # Header separator
        header = f"{'Metric'.ljust(max_key_length)} | {'Value'}"
        separator = "-" * len(header)

        # Format each metric with separators
        formatted_metrics = [
            (
                f"{key.ljust(max_key_length)} | {value:.4f}"
                if isinstance(value, float)
                else f"{key.ljust(max_key_length)} | {value}"
            )
            for key, value in metrics.items()
        ]

        # Combine everything
        output = [header, separator] + formatted_metrics
        return "\n".join(output)
