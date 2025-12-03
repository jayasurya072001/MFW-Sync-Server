import json
from PIL import Image
import numpy as np
# from model_utils import *
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import requests
from io import BytesIO
from dataclasses import dataclass
from torchvision import transforms
from torchvision.models import list_models, get_model, get_model_weights
from PIL import Image
from properties import *
import boto3

# model_dir = r'/content/drive/Shareddrives/profile-picture/models/31-dec'
# assert path.exists(model_dir)
# model_path = path.join(model_dir, 'model.pt')

disturbing_predictor = None
disturbing_predictor_loaded = False


image_size_map = {
    'resnet50': 224,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
}

image_crop_map = {
    'resnet50': 232,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
}

mean_map = {
    'resnet50': [0.485, 0.456, 0.406],
    'efficientnet_v2_s': [0.485, 0.456, 0.406],
    'efficientnet_v2_m': [0.485, 0.456, 0.406],
    'efficientnet_v2_l': [0.5, 0.5, 0.5],
    'efficientnet_b5': [0.485, 0.456, 0.406],
    'efficientnet_b6': [0.485, 0.456, 0.406],
    'efficientnet_b7': [0.485, 0.456, 0.406],
}

std_map = {
    'resnet50': [0.229, 0.224, 0.225],
    'efficientnet_v2_s': [0.229, 0.224, 0.225],
    'efficientnet_v2_m': [0.229, 0.224, 0.225],
    'efficientnet_v2_l': [0.5, 0.5, 0.5],
    'efficientnet_b5': [0.229, 0.224, 0.225],
    'efficientnet_b6': [0.229, 0.224, 0.225],
    'efficientnet_b7': [0.229, 0.224, 0.225],
}

def load_disturbing_model():
    model_path = "disturbing/disturbing_model.pt"
    with open('disturbing/disturbing_model_metadata.json') as f:
        metadata = json.load(f)


    class_map = metadata['class_map']
    rev_class_map = {v: k[:60] for k, v in class_map.items()}
    model_name = 'efficientnet_v2_m'
    # train_version_name = metadata['train_name']
    train_version_name = ""

    model =  DisturbingPredictor(model_path, model_name, rev_class_map, 0.5)

    return model, train_version_name

def get_transforms(model_name:str, augmentations:list, resize:int=None, convert_to_pil:bool=False, image_size:int=None):
  if image_size is None:
    image_size = image_size_map[model_name]
    # print('Using default image size for model:', image_size)
  else:
    print('Using `CUSTOM` image size for model:', image_size)
  mean = mean_map[model_name]
  std = std_map[model_name]
  transform_list = [
      transforms.Resize((image_size, image_size)),
      transforms.CenterCrop(image_size),
      *augmentations,
      transforms.ToTensor(),
      transforms.Normalize(mean=mean, std=std),
  ]
  if convert_to_pil:
    transform_list.insert(0, transforms.ToPILImage())
  return transforms.Compose(transform_list)

# -------------------------------
# Predictor Class
# -------------------------------
class DisturbingPredictor:
    def __init__(self, model_path, model_name, rev_flat_class_map,threshold=0.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(model_path, map_location=self.device, weights_only=False).eval()
        self.transform = get_transforms(model_name, [])
        self.rev_flat_class_map = rev_flat_class_map
        self.MIN_THRESHOLD = threshold

    def predict_on_pil_img(self, img: Image.Image):
        try:
            img_tensor = self.transform(img)
        except Exception:
            img_tensor = self.transform(img.convert("RGB"))

        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)

        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(img_tensor)

        # prob = torch.nn.functional.softmax(output, dim=1)
        prob = output.squeeze().cpu().numpy()  # Move output back to CPU before converting to NumPy

        # Debugging: Print dictionary of all classes with their probabilities
        all_class_prob_dict = {
            self.rev_flat_class_map[class_id]: round(float(prob[class_id]), 4)
            for class_id in range(len(prob))
            if float(prob[class_id]) > self.MIN_THRESHOLD  # Filter here
        }
        
        # Sort the dictionary by values in descending order
        sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda item: item[1], reverse=True))
        # print("All Class Probabilities (Sorted):", sorted_class_prob_dict)

        return sorted_class_prob_dict

    def predict_cv2_image(self, img: np.ndarray):
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return self.predict_on_pil_img(img_pil)
    

# -------------------------------
# Testing Helpers
# -------------------------------
def test_disturbing_url(predictor, image_url):
    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        pil_image = Image.open(BytesIO(response.content))
        return predictor.predict_on_pil_img(pil_image)
    except Exception as e:
        return {"error": f"Failed to process URL {image_url}: {str(e)}"}


def test_disturbing_image(predictor, frame):
    try:
        return predictor.predict_cv2_image(frame)
    except Exception as e:
        return {"error": f"Failed to process frame: {str(e)}"}


# -------------------------------
# Main Prediction Entry
# -------------------------------
def disturbing_prediction_main(url, user_id, threshold: float = 0.5):
    """
    Run disturbing content detection on an image URL.
    Returns:
      (is_disturbing, parent_label_str, child_label_str, probability_dict)
    """

    global disturbing_predictor, disturbing_predictor_loaded
    if not disturbing_predictor_loaded:
        disturbing_predictor, _ = load_disturbing_model()
        disturbing_predictor_loaded = True

    # Run inference
    results = test_disturbing_url(disturbing_predictor, url)

    if not results or "error" in results:
        return False, "", "", results

    # Take top prediction
    top_class, top_score = next(iter(results.items()))
    is_disturbing = top_score >= threshold

    parent_labels, child_labels = set(), set()
    parent_label_str, child_label_str, violation_label = "", "", ""

    if is_disturbing:
        parent_labels, child_labels = get_violation_acc_to_customer_config(
            parent_labels, child_labels, disturbing_client_config, top_class, user_id
        )
        print("Parent label:- ",parent_labels," Child_label:- ",child_labels)

        if parent_labels and child_labels:
            parent_label_str = ", ".join(parent_labels)
            child_label_str = ", ".join(child_labels)
            violation_label = parent_label_str
            
        else:
            is_disturbing = False
            violation_label = "Disturbing Content Not Detected"
    else:
        violation_label = "Disturbing Content Not Detected"

    return is_disturbing, parent_label_str, child_label_str, results