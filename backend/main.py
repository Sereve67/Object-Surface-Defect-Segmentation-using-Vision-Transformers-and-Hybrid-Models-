import base64
import os
import random
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch

from backend.schemas import ModelSummary, PredictionResponse
from src.dataset import discover_mvtec_samples, preprocess_image_for_inference
from src.model_factory import build_model
from src.utils import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_METRICS_FILENAMES,
    DEFAULT_WEIGHTS_FILENAMES,
    MAIN_MODEL_KEY,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    build_comparison_rows,
    load_metrics_payload,
)

app = FastAPI(title="MVTec AD Segmentation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.getenv("MVTEC_DATA_DIR", ROOT_DIR / "data" / "mvtec_ad"))
WEIGHTS_DIR = Path(os.getenv("MODEL_WEIGHTS_DIR", ROOT_DIR / "trained_models"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = {}
mvtec_samples = []


def encode_image(image, extension=".png"):
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError("Failed to encode image.")
    mime_type = "image/png" if extension == ".png" else "image/jpeg"
    return f"data:{mime_type};base64,{base64.b64encode(encoded).decode('utf-8')}"


def build_mask_visual(mask):
    colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    colored_mask[..., 1] = (mask * 180).astype(np.uint8)
    colored_mask[..., 2] = (mask * 255).astype(np.uint8)
    return colored_mask


def build_overlay(image_bgr, mask):
    colored_mask = build_mask_visual(mask)
    return cv2.addWeighted(image_bgr, 0.72, colored_mask, 0.48, 0.0)


def metrics_path_for(model_key):
    return ROOT_DIR / DEFAULT_METRICS_FILENAMES[model_key]


def weights_path_for(model_key):
    return WEIGHTS_DIR / DEFAULT_WEIGHTS_FILENAMES[model_key]


def load_available_models():
    loaded_models = {}
    for model_key in MODEL_ORDER:
        weights_path = weights_path_for(model_key)
        if not weights_path.exists():
            continue
        if model_key == "vit":
            model = build_model(model_key, image_size=256)   # trained at 256
        elif model_key == "transunet":
            model = build_model(model_key, image_size=256)   # trained at 256
        else:  # unet
            model = build_model(model_key, image_size=256)   # unet OK at 256
            
        checkpoint = torch.load(weights_path, map_location=device)

        # ✅ handle both cases
        if "model_state" in checkpoint:
            model.load_state_dict(checkpoint["model_state"])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()
        loaded_models[model_key] = model
    return loaded_models


def dataset_metrics_for(model_key):
    payload = load_metrics_payload(metrics_path_for(model_key))
    if not payload:
        return {}
    test_metrics = payload.get("test_metrics", {})
    return {
        "best_val_dice": payload.get("best_val_dice", 0.0),
        "best_val_miou": payload.get("best_val_miou", 0.0),
        "test_dice": test_metrics.get("dice", 0.0),
        "test_miou": test_metrics.get("miou", 0.0),
        "test_iou": test_metrics.get("iou", 0.0),
    }


from src.dataset import load_all_datasets

...

@app.on_event("startup")
async def startup_event():
    global models, mvtec_samples
    models = load_available_models()

    try:
        mvtec_samples = load_all_datasets(
            os.getenv("MVTEC_DATA_DIR", "./data/mvtec_ad"),
            os.getenv("DAGM_DATA_DIR", "./data/dagm2007"),
            os.getenv("NEU_DATA_DIR", "./data/NEU-DET"),
        )
    except Exception:
        mvtec_samples = []

@app.get("/models", response_model=list[ModelSummary])
def get_models():
    return [
        ModelSummary(
            model=model_key,
            display_name=MODEL_DISPLAY_NAMES[model_key],
            loaded=model_key in models,
            weights_path=str(weights_path_for(model_key)) if weights_path_for(model_key).exists() else None,
        )
        for model_key in MODEL_ORDER
    ]


@app.get("/metrics")
def get_metrics():
    payloads = {model_key: load_metrics_payload(metrics_path_for(model_key)) for model_key in MODEL_ORDER}
    return {
        "main_model": MAIN_MODEL_KEY,
        "histories": {model_key: payload.get("history", []) if payload else [] for model_key, payload in payloads.items()},
        "comparison": build_comparison_rows(payloads),
        "available_models": [model_key for model_key in MODEL_ORDER if model_key in models],
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    model: str = Query(default=MAIN_MODEL_KEY, pattern="^(vit|unet|transunet)$"),
):
    if model not in models:
        raise HTTPException(status_code=404, detail=f"Model '{model}' is not loaded.")

    contents = await file.read()
    image_buffer = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    original_height, original_width = image.shape[:2]

    image_size = 256
    input_tensor = preprocess_image_for_inference(image, image_size=image_size).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = models[model](input_tensor)
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

    resized_probabilities = cv2.resize(
        probabilities,
        (original_width, original_height),
        interpolation=cv2.INTER_LINEAR,
    )

    MODEL_THRESHOLDS = {
        "vit": 0.2,
        "unet": 0.3,
        "transunet": 0.25,
    }
    threshold = MODEL_THRESHOLDS.get(model, 0.3)

    binary_mask = (resized_probabilities > threshold).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    filtered_mask = np.zeros_like(binary_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 5 < area < 50000:
            filtered_mask[labels == i] = 1
    binary_mask = filtered_mask

    anomaly_score = float(resized_probabilities.mean())
    anomaly_area_ratio = float(binary_mask.mean())

    mask_visual = build_mask_visual(binary_mask)
    overlay_image = build_overlay(image, binary_mask)

    return PredictionResponse(
        filename=file.filename,
        model=model,
        model_name=MODEL_DISPLAY_NAMES[model],
        anomaly_score=anomaly_score,
        anomaly_area_ratio=anomaly_area_ratio,
        is_anomalous=bool(binary_mask.sum() > 0),
        mask_image=encode_image(mask_visual, extension=".png"),
        overlay_image=encode_image(overlay_image, extension=".jpg"),
        dataset_metrics=dataset_metrics_for(model),
    )


@app.get("/dataset/sample")
def get_dataset_sample(limit: int = 8, only_anomaly: bool = True):
    if not mvtec_samples:
        return []

    candidate_samples = [sample for sample in mvtec_samples if sample.is_anomaly] if only_anomaly else mvtec_samples
    if not candidate_samples:
        return []

    selected = random.sample(candidate_samples, min(limit, len(candidate_samples)))
    results = []

    for sample in selected:
        image = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
        if image is None:
            continue

        entry = {
            "filename": sample.filename,
            "category": sample.category,
            "defect_type": sample.defect_type,
            "is_anomaly": sample.is_anomaly,
            "image": encode_image(image, extension=".jpg"),
            "mask": None,
            "overlay": None,
        }

        if sample.mask_path:
            mask = cv2.imread(sample.mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                binary_mask = (mask > 0).astype(np.uint8)
                mask_visual = build_mask_visual(binary_mask)
                entry["mask"] = encode_image(mask_visual, extension=".png")
                entry["overlay"] = encode_image(build_overlay(image, binary_mask), extension=".jpg")

        results.append(entry)

    return results
