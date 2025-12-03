# import pickle
# import matplotlib.pyplot as plt

# import torch
# import os
# import json
# from matplotlib import pyplot as plt
# from PIL import Image
# import numpy as np
# import pandas as pd
# # from utils import *
# import numpy as np
# import requests
# from io import BytesIO
# import cv2
# import time

# from app.config import get_model_paths_config
# from app.config import get_strategy_config
# from app.services.inference.strategy import apply_strategy


# model_path_config = get_model_paths_config()

# # Set seeds for reproducibility
# seed = 42
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False
# np.random.seed(seed)

# #load once strategy
# strategy_map = get_strategy_config()


# from torchvision import transforms

# image_size_map = {
#     'resnet50': 224,
#     'efficientnet_v2_s': 384,
#     'efficientnet_v2_m': 480,
#     'efficientnet_v2_l': 480,
#     'efficientnet_b5': 456,
#     'efficientnet_b6': 528,
#     'efficientnet_b7': 600,
#     'swin_v2_b': 272,
#     'vgg16': 256
# }

# mean_map = {
#     'resnet50': [0.485, 0.456, 0.406],
#     'efficientnet_v2_s': [0.485, 0.456, 0.406],
#     'efficientnet_v2_m': [0.485, 0.456, 0.406],
#     'efficientnet_v2_l': [0.5, 0.5, 0.5],
#     'efficientnet_b5': [0.485, 0.456, 0.406],
#     'efficientnet_b6': [0.485, 0.456, 0.406],
#     'efficientnet_b7': [0.485, 0.456, 0.406],
#     'swin_v2_b': [0.485, 0.456, 0.406],
#     'vgg16': [0.485, 0.456, 0.406],
# }

# std_map = {
#     'resnet50': [0.229, 0.224, 0.225],
#     'efficientnet_v2_s': [0.229, 0.224, 0.225],
#     'efficientnet_v2_m': [0.229, 0.224, 0.225],
#     'efficientnet_v2_l': [0.5, 0.5, 0.5],
#     'efficientnet_b5': [0.229, 0.224, 0.225],
#     'efficientnet_b6': [0.229, 0.224, 0.225],
#     'efficientnet_b7': [0.229, 0.224, 0.225],
#     'swin_v2_b': [0.229, 0.224, 0.225],
#     'vgg16': [0.229, 0.224, 0.225]
# }

# def get_transforms(model_name:str, augmentations:list, resize:int=None, convert_to_pil:bool=False, image_size:int=None):
#   if image_size is None:
#     image_size = image_size_map[model_name]
#     # print('Using default image size for model:', image_size)
#   else:
#     print('Using `CUSTOM` image size for model:', image_size)
#   mean = mean_map[model_name]
#   std = std_map[model_name]
#   transform_list = [
#       transforms.Resize((image_size, image_size)),
#       transforms.CenterCrop(image_size),
#       *augmentations,
#       transforms.ToTensor(),
#       transforms.Normalize(mean=mean, std=std),
#   ]
#   if convert_to_pil:
#     transform_list.insert(0, transforms.ToPILImage())
#   return transforms.Compose(transform_list)



# def load_low_light_model_data(model_path_config, base_path = "app/core_models/"):
    
#     model_weight_path = base_path + model_path_config["Low_Light_Nudity"]["file_urls"]["model_weight_path"]
#     model_metadata_json_path = base_path + model_path_config["Low_Light_Nudity"]["file_urls"]["model_metadata_json_path"]
#     model_class_map_path = base_path + model_path_config["NuLow_Light_Nuditydity"]["file_urls"]["model_class_map_path"]
#     model_rev_flat_class_map_path = base_path + model_path_config["Low_Light_Nudity"]["file_urls"]["model_rev_flat_class_map_path"]
    
#     with open(model_metadata_json_path, 'r') as f:
#         metadata = json.load(f)

#     model_name = metadata['model_name']
#     image_size = metadata['image_size']

#     with open(model_class_map_path, 'rb') as f:
#         class_map = pickle.load(f)

#     with open(model_rev_flat_class_map_path, 'rb') as f:
#         rev_flat_class_map = pickle.load(f)

#     N_CLASSES = len(rev_flat_class_map)
    
#     return model_weight_path, model_name, image_size, class_map, rev_flat_class_map, N_CLASSES


# class Low_Light_Predictor:

#     def __init__(self, model_path: str, model_name: str, rev_flat_class_map, image_size: int = None, threshold: float = 0.5):
#         # Detect GPU or fallback to CPU
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         # print(f"Using device: {self.device}")

#         # Load model and move to the appropriate device
#         self.model = torch.load(model_path, weights_only = False, map_location=self.device).eval().to(self.device)

#         # Set up transformations (assume get_transforms is defined elsewhere)
#         self.transform = get_transforms(model_name, [], image_size=image_size)
#         self.threshold = threshold
#         self.rev_flat_class_map = rev_flat_class_map

#     def predict_on_pil_img(self, img: object):
#         global strategy_map
#         try:
#             img2 = self.transform(img)
#         except:
#             img2 = self.transform(img.convert('RGB'))

#         img2 = img2.unsqueeze(0).to(self.device)  # Move tensor to the appropriate device
        
#         with torch.no_grad():
#             output = self.model(img2)
        
#         prob = output.squeeze().cpu().numpy()  # Move tensor back to CPU for processing

#         # Debugging: Print dictionary of all classes with their probabilities
#         all_class_prob_dict = {self.rev_flat_class_map[class_id]: round(float(prob[class_id]), 4) for class_id in range(len(prob))}
#         # Sort the dictionary by values in descending order
#         sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda item: item[1], reverse=True)[:7])
#         # print("All Class Probabilities (Sorted):", sorted_class_prob_dict)
        
#         #Apply Strategy
#         final_result = apply_strategy(sorted_class_prob_dict, strategy_map)
#         # Get indices where probability >= threshold
#         class_idx = np.where(prob >= self.threshold)[0].tolist()
#         result = [self.rev_flat_class_map[class_id] for class_id in class_idx]
#         return final_result, sorted_class_prob_dict

#     def Low_Light_predict(self, image_path: str):
#         img = Image.open(image_path)
#         result, predicted_classes = self.predict_on_pil_img(img)
#         return img, result, predicted_classes

#     def predict_on_url(self, url: str):
#         response = requests.get(url)
#         img = Image.open(BytesIO(response.content))
#         result, predicted_classes = self.predict_on_pil_img(img)
#         return img, result, predicted_classes
  


# def test_low_light_url(predictor,image_url):
#     img, result, predicted_classes = predictor.predict_on_url(image_url)
#     # print('='*90)
#     # result_final = []
#     for idx,r in enumerate(result):
#         if r.split("/")[0] == "yes_bra":
#           result[idx] = "yes_bra"
#         # print(r)
#     # print('='*90)

#     # plt.imshow
    
#     return result, predicted_classes

# def test_image(predictor,image_path):
#     img, result, predicted_classes = predictor.predict(image_path)
#     # print('='*90)
#     for r in result:
#         if r.split("/")[0] == "yes_bra":
#           r = "yes_bra"
#     #     print(r)
#     # print('='*90)
    
#     return result, predicted_classes

# def test_cv2_frame(predictor,frame):
#     pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

#     pil_image.save("t.jpg")

#     result, predicted_classes = predictor.predict_on_pil_img(pil_image)
#     # print('='*90)
#     for idx,r in enumerate(result):
#         if r.split("/")[0] == "yes_bra":
#           result[idx] = "yes_bra"
#     #     print(r)
#     # print('='*90)
    
#     return result, predicted_classes






import os
import json
import pickle
import logging
from io import BytesIO

import numpy as np
import requests
from PIL import Image

import torch
from torchvision import transforms
from urllib.parse import urlparse

# Config getters (these should be available in your app)
from app.config import get_model_paths_config, get_strategy_config
from app.services.inference.strategy import apply_strategy
from app.utils.helpers import download_and_save_file, init_model_files_first_time
from app.logger_config import *

# -----------------------
# Seeds (keep or move to app startup)
# -----------------------
seed = 42
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(seed)

# -----------------------
# Small preprocess dictionaries
# -----------------------
IMAGE_SIZE_MAP = {
    'resnet50': 224,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
    'swin_v2_b': 272,
    'vgg16': 256
}

MEAN_STD = {m: ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            for m in IMAGE_SIZE_MAP}
MEAN_STD['efficientnet_v2_l'] = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def get_transforms(model_name: str, image_size: int = None):
    """
    Simple deterministic transform used by low-light predictor.
    """
    if image_size is None:
        image_size = IMAGE_SIZE_MAP[model_name]
    mean, std = MEAN_STD[model_name]
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


# -----------------------
# CLASS: LowLightPredictor
# -----------------------
class LowLightPredictor:
    """
    Lazy-loading low-light nudity predictor.

    Usage:
        p = LowLightPredictor()   # empty init
        ok, topk = p.predict_from_url(url)
    """

    def __init__(self):
        # configuration placeholders (loaded from app config)
        self.model_path_cfg = get_model_paths_config()
        self.strategy_map = get_strategy_config()
        self.logger = logging.getLogger(__name__)
        
        self.init_model()

        # model / metadata placeholders
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.rev_class_map = None
        self.transform = None
        self.threshold = 0.5

        # flags
        self.initialized = False
        

    # -----------------------
    # internal loader (uses config from config getter)
    # -----------------------
    def _load_model_files(self):
        if self.initialized:
            return

        self.logger.info("Loading low-light model files (lazy)...")

        base_path = "app/core_models/"
        
        try:
            cfg = self.model_path_cfg["Low_Light_Nudity"]["file_urls"]
        except KeyError as e:
            self.logger.error("Low_Light_Nudity config missing in model_path_config: %s", e)
            raise

        model_weight_path = os.path.join(base_path, cfg["model_weight_path"])
        metadata_json_path = os.path.join(base_path, cfg["model_metadata_json_path"])
        model_class_map_path = os.path.join(base_path, cfg["model_class_map_path"])
        model_rev_flat_class_map_path = os.path.join(base_path, cfg["model_rev_flat_class_map_path"])

        # load metadata
        with open(metadata_json_path, "r") as f:
            metadata = json.load(f)

        model_name = metadata["model_name"]
        image_size = metadata.get("image_size", IMAGE_SIZE_MAP.get(model_name, 224))

        # load class maps (pickle)
        with open(model_rev_flat_class_map_path, "rb") as f:
            self.rev_class_map = pickle.load(f)

        # load model (map to device)
        self.logger.info("Loading model weights from %s", model_weight_path)
        self.model = torch.load(model_weight_path, map_location=self.device, weights_only=False)
        self.model.eval()
        self.model.to(self.device)

        # prepare transform
        self.transform = get_transforms(model_name, image_size=image_size)

        # optional threshold override in metadata
        if "threshold" in metadata:
            self.threshold = float(metadata["threshold"])

        self.initialized = True
        self.logger.info("Low-light model loaded successfully (device=%s).", self.device)
    
    def init_model(self):
        init_model_files_first_time("Low_Light_Model", self.model_path_cfg)

    # -----------------------
    # Preprocess
    # -----------------------
    def _preprocess(self, pil_img: Image.Image):
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        return self.transform(pil_img).unsqueeze(0).to(self.device)

    # -----------------------
    # Inference on tensor -> returns numpy probs
    # -----------------------
    def _infer_tensor(self, tensor):
        with torch.no_grad():
            output = self.model(tensor)
        # output assumed shape [1, C] or [C]
        return output.squeeze().cpu().numpy()

    # -----------------------
    # High-level prediction helper
    # -----------------------
    def _predict_on_pil(self, pil_img: Image.Image):
        # ensure model loaded
        self._load_model_files()

        t = self._preprocess(pil_img)
        prob = self._infer_tensor(t)

        # Top-k optimization before mapping
        top_k = min(7, prob.shape[0])
        top_idx = np.argsort(prob)[::-1][:top_k]
        sorted_class_probs = {self.rev_class_map[int(i)]: float(prob[int(i)]) for i in top_idx}

        # Apply strategy, if any
        try:
            strategy_result = apply_strategy(sorted_class_probs, self.strategy_map)
        except Exception:
            # If apply_strategy fails, just return topk mapping
            strategy_result = list(sorted_class_probs.keys())

        # classes above threshold
        class_idx = np.where(prob >= self.threshold)[0].tolist()
        identified = [self.rev_class_map[int(i)] for i in class_idx]

        return strategy_result, sorted_class_probs, identified

    # -----------------------
    # Public API: predict from url
    # -----------------------
    def predict_from_url(self, url: str):
        """
        Download image from url and run prediction.

        Returns:
            strategy_result (list), sorted_topk_probs (dict), identified_classes (list)
        """
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        pil_img = Image.open(BytesIO(resp.content))

        strategy_result, topk, identified = self._predict_on_pil(pil_img)

        # normalize some labels (legacy behavior kept)
        normalized = []
        for lbl in strategy_result:
            if isinstance(lbl, str) and lbl.split("/")[0] == "yes_bra":
                normalized.append("yes_bra")
            else:
                normalized.append(lbl)

        return normalized, topk, identified

    # -----------------------
    # Public API: predict from local image path
    # -----------------------
    def predict_from_image(self, image_path: str):
        pil_img = Image.open(image_path)
        strategy_result, topk, identified = self._predict_on_pil(pil_img)

        normalized = []
        for lbl in strategy_result:
            if isinstance(lbl, str) and lbl.split("/")[0] == "yes_bra":
                normalized.append("yes_bra")
            else:
                normalized.append(lbl)

        return normalized, topk, identified

    # -----------------------
    # Public API: predict from OpenCV frame (BGR numpy array)
    # -----------------------
    def predict_from_cv2_frame(self, frame_bgr: np.ndarray):
        # convert to PIL RGB
        pil = Image.fromarray(frame_bgr[:, :, ::-1])
        strategy_result, topk, identified = self._predict_on_pil(pil)

        normalized = []
        for lbl in strategy_result:
            if isinstance(lbl, str) and lbl.split("/")[0] == "yes_bra":
                normalized.append("yes_bra")
            else:
                normalized.append(lbl)

        return normalized, topk, identified