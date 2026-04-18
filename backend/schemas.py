from typing import Optional

from pydantic import BaseModel


class ModelSummary(BaseModel):
    model: str
    display_name: str
    loaded: bool
    weights_path: Optional[str] = None


class PredictionResponse(BaseModel):
    filename: str
    model: str
    model_name: str
    anomaly_score: float
    anomaly_area_ratio: float
    is_anomalous: bool
    mask_image: str
    overlay_image: str
    dataset_metrics: dict
