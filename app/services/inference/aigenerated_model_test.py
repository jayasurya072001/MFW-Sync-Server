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

aigenerated_predictor = None
aigenerated_predictor_loaded = False


image_size_map = {
    'resnet50': 224,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
    'swin_v2_b': 272
}

image_crop_map = {
    'resnet50': 232,
    'efficientnet_v2_s': 384,
    'efficientnet_v2_m': 480,
    'efficientnet_v2_l': 480,
    'efficientnet_b5': 456,
    'efficientnet_b6': 528,
    'efficientnet_b7': 600,
    'swin_v2_b': 256
}

mean_map = {
    'resnet50': [0.485, 0.456, 0.406],
    'efficientnet_v2_s': [0.485, 0.456, 0.406],
    'efficientnet_v2_m': [0.485, 0.456, 0.406],
    'efficientnet_v2_l': [0.5, 0.5, 0.5],
    'efficientnet_b5': [0.485, 0.456, 0.406],
    'efficientnet_b6': [0.485, 0.456, 0.406],
    'efficientnet_b7': [0.485, 0.456, 0.406],
    'swin_v2_b': [0.485, 0.456, 0.406]
}

std_map = {
    'resnet50': [0.229, 0.224, 0.225],
    'efficientnet_v2_s': [0.229, 0.224, 0.225],
    'efficientnet_v2_m': [0.229, 0.224, 0.225],
    'efficientnet_v2_l': [0.5, 0.5, 0.5],
    'efficientnet_b5': [0.229, 0.224, 0.225],
    'efficientnet_b6': [0.229, 0.224, 0.225],
    'efficientnet_b7': [0.229, 0.224, 0.225],
    'swin_v2_b': [0.229, 0.224, 0.225]
}

def load_aigenerated_model():
    model_path = "aigenerated/aigenerated_model.pt"
    with open('aigenerated/aigenerated_model_metadata.json') as f:
        metadata = json.load(f)


    # class_map = metadata['class_map']
    # rev_class_map = {v: k[:60] for k, v in class_map.items()}
    model_name = metadata['model_name']
    # train_version_name = metadata['train_name']
    train_version_name = ""

    model =  AIGeneratedPredictor(model_path, model_name)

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

class AIGeneratedPredictor:
    def __init__(self, model_path, model_name):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = torch.load(model_path, map_location=self.device, weights_only=False).eval()
        self.transform = get_transforms(model_name, [])
        
    def predict_on_pil_img(self, img: Image.Image):
        try:
            try:
                img_transformed = self.transform(img)
            except:
                img_transformed = self.transform(img.convert('RGB'))
            img_transformed = img_transformed.unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(img_transformed)
                
            prob = output.squeeze().cpu().numpy()
            label = "AI" if prob > 0.5 else "NON_AI"
            return {label: prob}  # Return as dict
        except Exception as e:
            print(f"Error processing image : {e}")
            return {"error": str(e)}
        

    def predict_on_url(self, url: str):
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        probability = self.predict_on_pil_img(img)
        return img, probability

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
    

def test_aigenerated_url(predictor,image_url):
    response = requests.get(image_url)
    pil_image = Image.open(BytesIO(response.content))
    result = predictor.predict_on_pil_img(pil_image)  
    return result

def test_aigenerated_image(predictor,frame):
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


def aigenerated_prediction_main(url):
    global aigenerated_predictor, aigenerated_predictor_loaded
    
    if not aigenerated_predictor_loaded:
        aigenerated_predictor, train_version_name = load_aigenerated_model()
        aigenerated_predictor_loaded = True
    
    parent_labels = set()
    child_labels = set()
    parent_label_str = ""
    child_label_str = ""
    
    AIGenerated_dict = test_aigenerated_url(aigenerated_predictor, url)
    print("============================================")
        # print("AIGenerated detected class:- ", AIGenerated_dict)
        
        # Get top class and score
    is_AIGenerated = False
    violation_label = ''
    if AIGenerated_dict:
        top_class, top_score = next(iter(AIGenerated_dict.items()))
        print(f"Top Class: {top_class}, Confidence: {top_score}")
        print("============================================")
        if top_score >= 0.5:
            is_AIGenerated = True
            # parent_label, child_label = get_violation_acc_to_customer_config(parent_labels, child_labels, aigenerated_client_config, top_class)

            # if len(parent_label) > 0 and len(child_label) > 0:
            #     parent_label_str = ", ".join(parent_label)
            #     child_label_str = ", ".join(child_label)
            #     violation_label = parent_label_str
            # else:
            #     is_AIGenerated = False
            #     violation_label = "AIGenerated Content Not Detected"
        else:
            is_AIGenerated = False
            violation_label = "AIGenerated Content Not Detected"


    if is_AIGenerated:
        print(f"AIGenerated Content Detected: {violation_label}")
        return is_AIGenerated, "AI Generated Visuals Detected", child_label_str, top_class
    else:
        return False, "", "", top_class