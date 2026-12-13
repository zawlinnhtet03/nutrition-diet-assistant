"""Food-101 vision classifier with lazy PyTorch imports and config-driven paths."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image

from nutrion.config import get_logger, resolve_model_dir

logger = get_logger("nutrion.vision")


class NutriNetVision:
    def __init__(self, model_dir: Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else resolve_model_dir()
        self.load_info: dict[str, Any] = {}
        self.suspect_weights = False
        self.weight_overlap = 0.0
        self.arch = "resnet50"
        self.is_scripted = False
        self.class_names: list[str] = []
        self.model: Any = None
        self.transform: Any = None
        self.setup_models()

    def _load_class_names(self) -> list[str]:
        class_names: list[str] = []
        txt_path = self.model_dir / "food101_classes.txt"
        if txt_path.is_file():
            try:
                class_names = [
                    ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()
                ]
            except Exception as exc:
                logger.warning("Failed reading %s: %s", txt_path, exc)
                class_names = []
        if len(class_names) < 101:
            logger.warning("Expected 101 Food-101 classes, found %d; falling back to generic labels", len(class_names))
            class_names = [f"class_{i}" for i in range(101)]
        return class_names

    @staticmethod
    def _clean_state_key(key: str) -> str:
        for prefix in ("module.", "model.", "backbone."):
            if key.startswith(prefix):
                return key[len(prefix) :]
        return key

    def _load_meta(self) -> dict[str, Any]:
        meta_path = self.model_dir / "food101_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return meta if isinstance(meta, dict) else {}
            except Exception as exc:
                logger.warning("Failed reading %s: %s", meta_path, exc)
        return {}

    def _try_load_class_names_from_ckpt(self, ckpt: dict[str, Any]) -> None:
        def _set_if_valid(names: Any) -> bool:
            if isinstance(names, list) and len(names) == 101 and all(isinstance(x, str) for x in names):
                self.class_names = names
                return True
            return False

        for key in ("classes", "class_names", "labels", "labels_map"):
            if _set_if_valid(ckpt.get(key)):
                return
        for meta_key in ("meta", "args", "hparams", "config"):
            meta = ckpt.get(meta_key)
            if isinstance(meta, dict):
                for key in ("classes", "class_names", "labels", "labels_map"):
                    if _set_if_valid(meta.get(key)):
                        return

    def setup_models(self) -> None:
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as T
        except ImportError as exc:
            raise ImportError(
                "PyTorch/torchvision not installed. Install vision extras with: uv sync --extra vision"
            ) from exc

        model_path = self.model_dir / "food101_model.pth"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Food-101 weights not found at {model_path}. Set NUTRION_MODEL_DIR or place food101_model.pth there."
            )

        meta = self._load_meta()
        if isinstance(meta.get("arch"), str) and meta["arch"].strip():
            self.arch = meta["arch"].strip()

        self.class_names = self._load_class_names()
        if isinstance(meta.get("class_names"), list) and len(meta["class_names"]) == 101:
            self.class_names = [str(x) for x in meta["class_names"]]

        self.load_info = {"path": str(model_path), "arch": self.arch}
        disable_ts = os.getenv("NUTRION_DISABLE_TORCHSCRIPT", os.getenv("NUTRINET_DISABLE_TORCHSCRIPT", "0")) == "1"

        if not disable_ts:
            try:
                self.model = torch.jit.load(str(model_path), map_location="cpu").eval()
                self.is_scripted = True
                self.load_info["mode"] = "torchscript"
                logger.info("Loaded TorchScript Food-101 model from %s", model_path)
            except Exception as exc:
                self.is_scripted = False
                self.load_info["torchscript_error"] = str(exc)

        if self.model is None:
            try:
                ckpt = torch.load(str(model_path), map_location="cpu", weights_only=True)
            except Exception:
                logger.warning("weights_only=True load failed for %s; retrying standard torch.load", model_path)
                ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)

            state_dict = None
            if isinstance(ckpt, dict):
                self._try_load_class_names_from_ckpt(ckpt)
                for key in ("state_dict", "model_state_dict", "model", "net"):
                    if isinstance(ckpt.get(key), dict):
                        state_dict = ckpt[key]
                        break
            if state_dict is None:
                state_dict = ckpt if isinstance(ckpt, dict) else {}

            backbone = models.resnet50(weights=None)
            backbone.fc = torch.nn.Linear(backbone.fc.in_features, len(self.class_names))

            cleaned = {self._clean_state_key(k): v for k, v in state_dict.items()}
            remapped: dict[str, Any] = {}
            for k, v in cleaned.items():
                if k.startswith("fc.1."):
                    remapped["fc." + k[len("fc.1.") :]] = v
                else:
                    remapped[k] = v
            if "classifier.weight" in remapped and "classifier.bias" in remapped:
                remapped["fc.weight"] = remapped["classifier.weight"]
                remapped["fc.bias"] = remapped["classifier.bias"]

            target_sd = backbone.state_dict()
            overlap = sum(1 for k in remapped if k in target_sd)
            shape_match = sum(
                1
                for k, v in remapped.items()
                if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape)
            )
            total = max(len(target_sd), 1)
            self.weight_overlap = shape_match / total
            missing, unexpected = backbone.load_state_dict(remapped, strict=False)
            self.model = backbone.eval()
            self.suspect_weights = self.weight_overlap < 0.5
            self.load_info.update(
                {
                    "mode": "state_dict",
                    "keys_in_common": overlap,
                    "shape_match_ratio": round(self.weight_overlap, 3),
                    "total_params_keys": len(target_sd),
                    "missing_keys_count": len(missing),
                    "unexpected_keys_count": len(unexpected),
                }
            )
            logger.info(
                "Loaded Food-101 ResNet50 state_dict: shape_match=%.1f%% missing=%d unexpected=%d",
                self.weight_overlap * 100.0,
                len(missing),
                len(unexpected),
            )

        self.transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "is_scripted": self.is_scripted,
            "weight_overlap": round(self.weight_overlap, 3),
            "suspect_weights": self.suspect_weights,
            **self.load_info,
        }

    def classify_food(self, food_image: Image.Image) -> tuple[str, float]:
        import torch

        try:
            tensor = self.transform(food_image).unsqueeze(0)
            with torch.no_grad():
                outputs = self.model(tensor)
                if outputs.ndim == 1:
                    outputs = outputs.unsqueeze(0)
                probs = torch.softmax(outputs, dim=1)
                conf, idx = torch.max(probs, 1)
                pred_idx = int(idx.item())
                name = (
                    self.class_names[pred_idx]
                    if 0 <= pred_idx < len(self.class_names)
                    else f"class_{pred_idx}"
                )
                return name, float(conf.item())
        except Exception as exc:
            logger.exception("Food classification failed: %s", exc)
            return "unknown_food", 0.0

    def classify_topk(self, food_image: Image.Image, k: int = 5) -> list[tuple[int, str, float]]:
        import torch

        try:
            tensor = self.transform(food_image).unsqueeze(0)
            with torch.no_grad():
                outputs = self.model(tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                k = max(1, min(int(k), probs.shape[0]))
                top_p, top_i = torch.topk(probs, k)
                return [
                    (
                        idx,
                        self.class_names[idx] if 0 <= idx < len(self.class_names) else f"class_{idx}",
                        float(p),
                    )
                    for idx, p in zip(top_i.tolist(), top_p.tolist(), strict=True)
                ]
        except Exception as exc:
            logger.exception("Top-k classification failed: %s", exc)
            return []

    @staticmethod
    def estimate_portion(_image: Image.Image) -> float:
        return 200.0

    @staticmethod
    def get_health_recommendations(nutrition: dict[str, Any]) -> str:
        calories = float(nutrition.get("calories", 0) or 0)
        protein = float(nutrition.get("protein_g", 0) or 0)
        carbs = float(nutrition.get("carbs_g", 0) or 0)
        fat = float(nutrition.get("fat_g", 0) or 0)
        tips = []
        if calories > 300:
            tips.append("High calorie - consider portion control")
        if protein > 20:
            tips.append("Good protein source")
        if carbs > 50:
            tips.append("High in carbs - good for energy")
        if fat > 15:
            tips.append("Moderate fat - balance with other meals")
        return " | ".join(tips) if tips else "Balanced choice"

    def analyze_image(self, image: Image.Image) -> list[dict[str, Any]]:
        import time

        start = time.perf_counter()
        food_name, confidence = self.classify_food(image)
        portion = self.estimate_portion(image)
        top_k = self.classify_topk(image, k=3)
        logger.info(
            "Food-101 inference | pred=%s | conf=%.1f%% | latency_ms=%.1f",
            food_name,
            confidence * 100.0,
            (time.perf_counter() - start) * 1000.0,
        )
        return [
            {
                "name": food_name,
                "confidence": confidence,
                "portion": portion,
                "top_k": top_k,
            }
        ]
