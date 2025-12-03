import os
import json
import pickle
import requests
import numpy as np
import torch
from io import BytesIO
from PIL import Image
from torchvision import transforms
from urllib.parse import urlparse
import logging

from app.config import (
    get_model_paths_config,
    get_base_config,
    get_strategy_config
)

from app.services.inference.strategy import apply_strategy
from app.services.inference.low_light_nudity import LowLightPredictor

from app.utils.helpers import (
    get_violation_acc_to_customer_config,
    load_client_config,
    init_model_files_first_time
)

from app.logger_config import *

# -------------------------------------------------------------------
# STATIC PREPROCESS DICTIONARIES
# -------------------------------------------------------------------

IMAGE_SIZE_MAP = {
    'resnet50': 224,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
    'swin_v2_b': 272,
    'vgg16': 256,
}

MEAN_STD = {m: ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            for m in IMAGE_SIZE_MAP}
MEAN_STD['efficientnet_v2_l'] = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def get_transforms(model_name: str, image_size=None):
    if image_size is None:
        image_size = IMAGE_SIZE_MAP[model_name]

    mean, std = MEAN_STD[model_name]

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


# -------------------------------------------------------------------
# MAIN CLASS (Empty init + Internal loading)
# -------------------------------------------------------------------

class NudityPredictor:
    """
    Single-entrypoint prediction class.
    No arguments to __init__().
    Models, configs, transforms all auto-loaded inside.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logging.getLogger(__name__)
        

        # ---- Load Global Configs ----
        self.strategy_map = get_strategy_config()
        self.model_path_cfg = get_model_paths_config()
        self.base_config_json = get_base_config()
        
        self.init_model()

        # ---- Model placeholders ----
        self.model = None
        self.low_light_model = None

        # ---- Metadata placeholders ----
        self.transform = None
        self.rev_class_map = None
        self.client_config = None

        # Lazy load on first prediction
        self.initialized = False
        self.low_light_initialized = False

    # -------------------------------------------------------------------
    # HELPER: LOAD MAIN MODEL ONCE
    # -------------------------------------------------------------------
    def init_model(self):
        init_model_files_first_time("Nudity", self.model_path_cfg)

        
        
    def _load_main_nudity_model(self):
        print("check initi 1")
        if self.initialized:
            return

        cfg = self.model_path_cfg["Nudity"]["file_urls"]
        base_path = "app/core_models/"

        # metadata
        metadata_path = os.path.join(base_path, cfg["model_metadata_json_path"])
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        model_path = os.path.join(base_path, cfg["model_weight_path"])
        class_map_path = os.path.join(base_path, cfg["model_rev_flat_class_map_path"])
        
        client_cfg_path = os.path.join(base_path, cfg["client_config_path"])

        # class map
        with open(class_map_path, "rb") as f:
            self.rev_class_map = pickle.load(f)

        # model
        self.model = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.eval()
        self.model.to(self.device)

        # transforms
        self.transform = get_transforms(metadata["model_name"], metadata["image_size"])

        # client config
        self.client_config = load_client_config("Nudity", client_cfg_path)

        self.initialized = True

    # -------------------------------------------------------------------
    # HELPER: LOAD LOW-LIGHT MODEL ONCE
    # -------------------------------------------------------------------
    def _load_low_light_model(self):
        if self.low_light_initialized:
            return

        self.low_light_model = LowLightPredictor()
        self.low_light_initialized = True
        

    # -------------------------------------------------------------------
    # PREPROCESS
    # -------------------------------------------------------------------
    def _preprocess(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.transform(img).unsqueeze(0).to(self.device)

    # -------------------------------------------------------------------
    # PREDICT SINGLE IMAGE
    # -------------------------------------------------------------------
    def _predict_tensor(self, t):
        with torch.no_grad():
            logits = self.model(t)
        return logits.squeeze().cpu().numpy()

    def _predict_image(self, img):
        t = self._preprocess(img)
        prob = self._predict_tensor(t)

        top_idx = np.argsort(prob)[::-1][:7]
        sorted_dict = {self.rev_class_map[i]: float(prob[i]) for i in top_idx}
        print(sorted_dict)
        final = apply_strategy(sorted_dict, self.strategy_map)
        return final, sorted_dict

    # -------------------------------------------------------------------
    # PUBLIC: PREDICT FROM URL
    # -------------------------------------------------------------------
    def predict_from_url(self, url, user_id):
        # load models lazily
        self._load_main_nudity_model()
        self._load_low_light_model()

        img = Image.open(BytesIO(requests.get(url).content))
        predicted, top7 = self._predict_image(img)
        

        if predicted:
            updated = self._update_labels(predicted)

            # low-light validation
            if "yes_image_attributes/low_light" in updated:
                ll_labels, _, _ = self.low_light_model.predict_from_url(url)
                if "na/non_nudity" in ll_labels:
                    updated.remove("yes_image_attributes/low_light")
                else:
                    updated.extend(ll_labels)

            parent, child = get_violation_acc_to_customer_config(
                set(), set(), self.client_config, updated, user_id
            )

            if parent and child:
                return True, ", ".join(parent), ", ".join(child), top7

        return False, "", "", top7

    # -------------------------------------------------------------------
    # BASE CONFIG LOGIC
    # -------------------------------------------------------------------
    def _update_labels(self, labels):
        tag_map = {i["Classes"]: i["Base"] for i in self.base_config_json}

        found = {t: tag_map[t] for t in labels if t in tag_map}
        missing = [t for t in labels if t not in tag_map]

        if not found:
            return missing

        points = sorted({int(v[1:]) for v in found.values()})
        lowest = points[:2]  # Keep lowest 2 levels

        result = [t for t, b in found.items() if int(b[1:]) in lowest]
        result.extend(missing)
        return result




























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

# from app.config import get_model_paths_config, get_base_config
# from app.config import get_strategy_config
# from app.services.inference.strategy import apply_strategy
# from app.services.inference.low_light_nudity import Low_Light_Predictor, load_low_light_model_data, test_low_light_url

# from app.utils.helpers import get_violation_acc_to_customer_config, load_client_config
# # Set seeds for reproducibility

# seed = 42
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False
# np.random.seed(seed)

# #load once strategy
# strategy_map = get_strategy_config()

# model_path_config = get_model_paths_config()

# base_config_json = get_base_config()


# predictor = None
# predictor_loaded = False

# low_light_predictor = None
# low_light_predictor_loaded = False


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



# def load_model_data(model_path_config, base_path = "app/core_models/"):
#     model_weight_path = base_path + model_path_config["Nudity"]["file_urls"]["model_weight_path"]
#     model_metadata_json_path = base_path + model_path_config["Nudity"]["file_urls"]["model_metadata_json_path"]
#     model_class_map_path = base_path + model_path_config["Nudity"]["file_urls"]["model_class_map_path"]
#     model_rev_flat_class_map_path = base_path + model_path_config["Nudity"]["file_urls"]["model_rev_flat_class_map_path"]
#     client_config_path = base_path + model_path_config["Nudity"]["file_urls"]["nudity_config.json"]
    
#     with open(model_metadata_json_path, 'r') as f:
#         metadata = json.load(f)

#     model_name = metadata['model_name']
#     image_size = metadata['image_size']
#     train_version_name = metadata['train_name']

#     # print(f'model_path: {model_path}')
#     # print(f'model_name: {model_name}')
#     # print(f'image_size: {image_size}')

#     with open(model_class_map_path, 'rb') as f:
#         class_map = pickle.load(f)

#     with open(model_rev_flat_class_map_path, 'rb') as f:
#         rev_flat_class_map = pickle.load(f)

#     N_CLASSES = len(rev_flat_class_map)
    
#     return model_weight_path, model_name, image_size, class_map, rev_flat_class_map, N_CLASSES, train_version_name, client_config_path

# class Predictor:

#     def __init__(self, model_path: str, model_name: str, rev_flat_class_map, client_config_path, image_size: int = None, threshold: float = 0.5):
#         # Detect GPU or fallback to CPU
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         # print(f"Using device: {self.device}")

#         # Load model and move to the appropriate device
#         self.model = torch.load(model_path, weights_only = False, map_location=self.device).eval().to(self.device)

#         # Set up transformations (assume get_transforms is defined elsewhere)
#         self.transform = get_transforms(model_name, [], image_size=image_size)
#         self.threshold = threshold
#         self.rev_flat_class_map = rev_flat_class_map
#         self.client_config = load_client_config("Nudity", client_config_path)

#     def predict_on_pil_img(self, img: object):
#         global strategy_map
#         try:
#             img2 = self.transform(img)
#         except:
#             img2 = self.transform(img.convert('RGB'))

#         img2 = img2.unsqueeze(0).to(self.device)  # Move tensor to the appropriate device
        
#         with torch.no_grad():
#             output = self.model(img2)
        
#         # Apply softmax to convert logits → probabilities
#         # prob = torch.nn.functional.softmax(output, dim=1)
#         prob = output.squeeze().cpu().numpy()  # Move output back to CPU before converting to NumPy

#         # Debugging: Print dictionary of all classes with their probabilities
#         all_class_prob_dict = {self.rev_flat_class_map[class_id]: round(float(prob[class_id]), 4) for class_id in range(len(prob))}
#         # Sort the dictionary by values in descending order
#         # sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda item: item[1], reverse=True))
#         sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda item: item[1], reverse=True)[:7])
#         # print("All Class Probabilities (Sorted):", sorted_class_prob_dict)
        
#         #Apply Strategy
#         final_result = apply_strategy(sorted_class_prob_dict, strategy_map)
#         # Get indices where probability >= threshold
#         class_idx = np.where(prob >= self.threshold)[0].tolist()
#         result = [self.rev_flat_class_map[class_id] for class_id in class_idx]

#         return final_result, sorted_class_prob_dict

#     def predict(self, image_path: str):
#         img = Image.open(image_path)
#         result, predicted_classes = self.predict_on_pil_img(img)
#         return img, result, predicted_classes

#     def predict_on_url(self, url: str):
#         response = requests.get(url)
#         img = Image.open(BytesIO(response.content))
#         result, predicted_classes = self.predict_on_pil_img(img)
#         return img, result, predicted_classes
  


#     def test_url(self, predictor,image_url):
#         img, result, predicted_classes = predictor.predict_on_url(image_url)
#         # print('='*90)
#         # result_final = []
#         for idx,r in enumerate(result):
#             if r.split("/")[0] == "yes_bra":
#                 result[idx] = "yes_bra"
#         #     print(r)
#         # print('='*90)

#         # plt.imshow
        
#         return result, predicted_classes



#     def update_labels_with_base_config(self, df, input_tags):
#         # Convert JSON data into a dictionary for quick lookup
#         tag_points = {item["Classes"]: item["Base"] for item in df}

#         # Separate found and not found tags
#         found_tags = {tag: tag_points[tag] for tag in input_tags if tag in tag_points}
#         not_found_tags = [tag for tag in input_tags if tag not in tag_points]

#         # If no valid tags are found, return only the not found tags
#         if not found_tags:
#             return not_found_tags

#         # Extract numerical values from base tags (e.g., "B1" -> 1, "B2" -> 2)
#         sorted_points = sorted({int(point[1:]) for point in found_tags.values()})  # Unique base levels sorted

#         # Determine the lowest one or two ranks
#         lowest_points = sorted_points[:2]  # Get at most two lowest unique values

#         # Collect tags that match the lowest two base levels
#         result_tags = [tag for tag, point in found_tags.items() if int(point[1:]) in lowest_points]

#         # Append not found tags to the result list
#         result_tags.extend(not_found_tags)

#         return result_tags

#     def refresh_nudity_Model_predictor(self):
#         global predictor, predictor_loaded
        
#         # Reset loaded flags
#         predictor_loaded = False

#         # Force reload by directly initializing again
#         model_path, model_name, image_size, class_map, rev_flat_class_map, N_CLASSES, train_version_name, client_config_path = load_model_data(model_path_config)  
#         predictor = Predictor(model_path, model_name, rev_flat_class_map, client_config_path, image_size)
#         predictor_loaded = True

#     print("Nudity refreshed successfully!")


#     def refresh_low_light_nudity_Model_predictor(self):
#         global low_light_predictor, low_light_predictor_loaded
        
#         low_light_predictor_loaded = False
        
#         low_light_model_path, low_light_model_name, low_light_image_size, low_light_class_map, low_light_rev_flat_class_map, low_light_N_CLASSES = load_low_light_model_data()  
#         low_light_predictor = Low_Light_Predictor(low_light_model_path, low_light_model_name, low_light_rev_flat_class_map, low_light_image_size)
#         low_light_predictor_loaded = True
        
#         print("Low light refreshed")


#     def nudity_prediction_main(self, url, user_id):
        
#         global predictor, predictor_loaded, low_light_predictor, low_light_predictor_loaded, base_config_json
#         if not predictor_loaded:
            
#             model_path, model_name, image_size, class_map, rev_flat_class_map, N_CLASSES, train_version_name, client_config_path = load_model_data(model_path_config)  
#             predictor = Predictor(model_path, model_name,rev_flat_class_map, client_config_path, image_size)
#             predictor_loaded = True
            
#         if not low_light_predictor_loaded:
#             low_light_model_path, low_light_model_name, low_light_image_size, low_light_class_map, low_light_rev_flat_class_map, low_light_N_CLASSES = load_low_light_model_data()  
#             low_light_predictor = Low_Light_Predictor(low_light_model_path, low_light_model_name,low_light_rev_flat_class_map, low_light_image_size)
#             low_light_predictor_loaded = True
        
#         parent_labels = set()
#         child_labels = set()
#         parent_label_str = ""
#         child_label_str = ""
        
#         # user_id = "surya2001"
#         predicted_labels, predicted_classes = self.test_url(predictor, url)
#         print(f"Nudity Predictions:{predicted_labels}")
#         if predicted_labels:
#             update_labels = self.update_labels_with_base_config(base_config_json, predicted_labels)
#             if update_labels.__contains__("yes_image_attributes/low_light"):
#                 result, predictions = test_low_light_url(low_light_predictor, url)
#                 # print("Low Light Result:- ", result)
#                 if result.__contains__("na/non_nudity"):
#                     update_labels.remove("yes_image_attributes/low_light")
#                     # print("Negative Low Light ")
#                 else:
#                     update_labels.extend(result)
#                     # print("Positive Low Light Nudity")
#             # print(f"final update labels:- {update_labels}")
#             parent_label, child_label = get_violation_acc_to_customer_config(parent_labels,child_labels, predictor.client_config ,update_labels,user_id)
#             # print("Parent label:- ",parent_label," Child_label:- ",child_label)
#             if len(parent_label) > 0 and len(child_label) > 0:
                
#                 parent_label_str = ", ".join(parent_label)
#                 child_label_str = ", ".join(child_label)
#                 return True, parent_label_str, child_label_str, predicted_classes
#             else:
#                 return False, "", "", predicted_classes
#         else: 
#             return False, "", "", predicted_classes
