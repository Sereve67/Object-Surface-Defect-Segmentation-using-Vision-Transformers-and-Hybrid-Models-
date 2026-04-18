from src.model_transunet import DefectTransUNet
from src.model_unet import DefectUNet
from src.model_vit import VisionTransformerSegmenter


def build_model(model_key, image_size):
    if model_key == "vit":
        return VisionTransformerSegmenter(image_size=image_size)
    if model_key == "unet":
        return DefectUNet()
    if model_key == "transunet":
        return DefectTransUNet(image_size=image_size)
    raise ValueError(f"Unsupported model '{model_key}'.")
