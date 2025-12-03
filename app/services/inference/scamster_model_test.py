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
from app.config import get_model_paths_config
from torchvision.models import list_models, get_model, get_model_weights
from PIL import Image

from app.utils.helpers import get_violation_acc_to_customer_config, load_client_config
from app.config import get_model_paths_config

# model_dir = r'/content/drive/Shareddrives/profile-picture/models/31-dec'
# assert path.exists(model_dir)
# model_path = path.join(model_dir, 'model.pt')

model_path_config = get_model_paths_config()

scamster_predictor = None
scamster_predictor_loaded = False



# client = boto3.client('rekognition', region_name=REGION_NAME, aws_access_key_id=AWS_ACCESS_KEY_ID,
#                           aws_secret_access_key=AWS_SECRET_ACCESS_KEY)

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

def load_scamster_model(model_path_config, base_path = "app/core_models/"):
    
    model_weight_path = base_path + model_path_config["Scamster"]["file_urls"]["model_weight_path"]
    model_metadata_json_path = base_path + model_path_config["Scamster"]["file_urls"]["model_metadata_json_path"]
    client_config_path = base_path + model_path_config["ObsceneGesture"]["file_urls"]["obscene_config.json"]
    
    
    with open(model_metadata_json_path) as f:
        metadata = json.load(f)

    

    class_map = metadata['class_map']
    rev_class_map = {v: k[:60] for k, v in class_map.items()}
    model_name = 'efficientnet_v2_m'
    train_version_name = metadata['train_name']
    
    client_config = load_client_config("Scamster", client_config_path)

    model =  ScamsterPredictor(model_weight_path, model_name, rev_class_map, client_config)

    return model, train_version_name

def get_transforms(model_name:str, augmentations:list, resize:int=None, convert_to_pil:bool=False, image_size:int=None):
  if image_size is None:
    image_size = image_size_map[model_name]
    print('Using default image size for model:', image_size)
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

class ScamsterPredictor:
    def __init__(self, model_path, model_name,rev_flat_class_map, client_config):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = torch.load(model_path, map_location=self.device, weights_only=False).eval()
        self.transform = get_transforms(model_name, [])
        self.rev_flat_class_map = rev_flat_class_map
        self.client_conf = client_config

#######################################################################

    def predict_on_pil_img(self, img: object):
        try:
            img2 = self.transform(img)
        except:
            img2 = self.transform(img.convert('RGB'))

        print(f"Shape before unsqueeze: {img2.shape}")
        if len(img2.shape) == 3:  # Add batch dimension if missing
            img2 = img2.unsqueeze(0)
        print(f"Shape after unsqueeze: {img2.shape}")

        # 🔹 Move input tensor to the same device as the model
        img2 = img2.to(self.device)

        with torch.no_grad():
            output = self.model(img2)

        # Apply softmax to convert logits → probabilities
        # prob = torch.nn.functional.softmax(output, dim=1)
        prob = output.squeeze().cpu().numpy()  # Move output back to CPU before converting to NumPy
        # print("-------")

        # Debugging: Print dictionary of all classes with their probabilities
        all_class_prob_dict = {self.rev_flat_class_map[class_id]: round(float(prob[class_id]), 4) for class_id in range(len(prob))}
        
        # Sort the dictionary by values in descending order
        sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda item: item[1], reverse=True))
        # print("All Class Probabilities (Sorted):", sorted_class_prob_dict)

        return sorted_class_prob_dict

    def predict(self, image_path: str):
        if isinstance(image_path, np.ndarray):
            img = Image.fromarray(image_path)  # Convert NumPy array to PIL Image
        else:
            img = Image.open(image_path)  # Load image from file path

        result = self.predict_on_pil_img(img)
        return result

    def predict_cv2_image(self, img: np.ndarray):
        """Predict directly on an image loaded with OpenCV (numpy array)."""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert OpenCV image to PIL Image
        # img_pil.save("res.jpg")
        result = self.predict_on_pil_img(img_pil)
        return result
    

def test_scamster_url(predictor,image_url):
    response = requests.get(image_url)
    pil_image = Image.open(BytesIO(response.content))
    result = predictor.predict_on_pil_img(pil_image)  
    return result

def test_scamster_image(predictor,frame):
    result = predictor.predict_cv2_image(frame)    
    return result

# def get_violation_acc_to_customer_config(parent_labels,child_labels,client_custom_model_config_json,predicted_label):
#     # print(client_custom_model_config_json)
#     for config_dict in client_custom_model_config_json:
#         if config_dict['customerId'] == "default":
#             # for pred in predicted_label:
#             if predicted_label in config_dict['categories'].keys():
#                 parent_labels.add(config_dict['categories'][predicted_label])
#                 child_labels.add(predicted_label)
                                   
#     return parent_labels, child_labels

# def detect_face_attributes(image_url):
#     age_low = None
#     # Step 1: Download the image from the URL
#     response = requests.get(image_url)
#     if response.status_code != 200:
#         # print("Failed to retrieve the image.")
#         return
    
#     image_bytes = BytesIO(response.content)

#     # Step 2: Call AWS Rekognition detect_faces API
#     response = client.detect_faces(
#         Image={'Bytes': image_bytes.getvalue()},
#         Attributes=['AGE_RANGE']  # This retrieves all attributes; we'll filter later
#     )

#     # Step 3: Process and display the results
#     for face in response['FaceDetails']:
#         age_low = face['AgeRange']['Low']

#     return age_low

def scamster_prediction_main(url, user_id):
    global scamster_predictor, scamster_predictor_loaded
    
    if not scamster_predictor_loaded:
        scamster_predictor, train_version_name = load_scamster_model(model_path_config)
        scamster_predictor_loaded = True
    
    parent_labels = set()
    child_labels = set()
    parent_label_str = ""
    child_label_str = ""
    
    Scamster_dict = test_scamster_url(scamster_predictor, url)
    # print("============================================")
        # print("Scamster detected class:- ", Scamster_dict)
        
        # Get top class and score
    is_Scamster = False
    violation_label = ''
    if Scamster_dict:
        top_class, top_score = next(iter(Scamster_dict.items()))
        # print(f"Top Class: {top_class}, Confidence: {top_score}")
        # print("============================================")
        if top_score >= 0.5:
        # If the score meets the threshold, it is initially considered a scamster
            is_Scamster = True
            # If the detected class is "old_white_male_between_45_to_70", we check the age
            # if top_class == "old_white_male_between_45_to_70":
            #     age = detect_face_attributes(url)
            #     # print("AGE DETECTED:",age)
            #     if age is not None:
            #         # Check the age
            #         if age < 35 or age > 70:
            #             # If age is less than 35, set as not a scamster
            #             is_Scamster = False
            #             violation_label = "Not a Scamster"
            #         elif age >= 35 and age <= 70:
            #             # If age between 35 and 70, it remains as a scamster (this is the default)
            #             is_Scamster = True
            #             violation_label = "Age between 35 and 70, Scamster"

            # Check if there are parent and child labels
            parent_label, child_label = get_violation_acc_to_customer_config(parent_labels, child_labels, scamster_predictor.client_conf , top_class,user_id)

            if len(parent_label) > 0 and len(child_label) > 0:
                parent_label_str = ", ".join(parent_label)
                child_label_str = ", ".join(child_label)
                violation_label = parent_label_str
            else:
                is_Scamster = False
                violation_label = "Scamster Not Detected"
        else:
            is_Scamster = False
            violation_label = "Scamster Not Detected"
    if is_Scamster:
        # print(f"Scamster Detected: {violation_label}")
        return is_Scamster, parent_label_str, child_label_str, Scamster_dict
    else:
        return False, "", "", Scamster_dict