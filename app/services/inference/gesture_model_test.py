import requests
from PIL import Image
from io import BytesIO
import time
import torch
from ultralytics import YOLO  # Assuming you are using YOLOv5 from the `ultralytics` package.
import json

from app.utils.helpers import get_violation_acc_to_customer_config, load_client_config
from app.config import get_model_paths_config

# from ultralytics.nn.tasks import DetectionModel

model_path_config = get_model_paths_config()

predictor = None
predictor_loaded = False

torch.serialization.add_safe_globals(["ultralytics.nn.tasks.DetectionModel"])

class YOLOPredictor:
    def __init__(self, model_path: str, model_meta_data_path: str, client_config_path: str, threshold: float = 0.5):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(model_path).to(self.device)  # YOLO model
        self.threshold = threshold
        self.train_version = ""
        self.client_config = load_client_config("ObsceneGesture", client_config_path)
        self.model_meta_data_path = model_meta_data_path

    def get_train_version_name(self):
        with open(self.model_meta_data_path, 'r') as f:
            metadata = json.load(f)

        self.train_version = metadata['train_name']
        return self.train_version

    def predict_on_pil_img(self, img: Image.Image):
        # Run YOLO inference with threshold
        results = self.model(source=img, conf=self.threshold, show=False, save=False)

        detections = []
        all_class_prob_dict = {}

        # Extract detections
        for box, cls, conf in zip(
            results[0].boxes.xyxy.tolist(),
            results[0].boxes.cls.tolist(),
            results[0].boxes.conf.tolist()
        ):
            x_min, y_min, x_max, y_max = map(int, box)
            label = str(results[0].names[int(cls)])

            # Keep the best score for each class
            all_class_prob_dict[label] = max(all_class_prob_dict.get(label, 0), round(conf, 4))

            detections.append({
                "label": label,
                "confidence": round(conf, 4),
                "bbox": [x_min, y_min, x_max, y_max]
            })

        # Sort classes by confidence
        sorted_class_prob_dict = dict(sorted(all_class_prob_dict.items(), key=lambda x: x[1], reverse=True))

        return {
            "detections": detections,
            "class_scores": sorted_class_prob_dict,
            "is_obscene": len(sorted_class_prob_dict) > 0
        }

    def predict(self, image_path: str):
        img = Image.open(image_path)
        return self.predict_on_pil_img(img)

    def predict_on_url(self, url: str):
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        return self.predict_on_pil_img(img)


def get_model_path(model_path_config, base_path = "app/core_models/"):
    model_weight_path = base_path + model_path_config["ObsceneGesture"]["file_urls"]["model_weight_path"]
    client_config_path = base_path + model_path_config["ObsceneGesture"]["file_urls"]["obscene_config.json"]
    
    return model_weight_path, client_config_path

def obscene_prediction_main(url, user_id):
    
    global predictor, predictor_loaded
    model_weight_path, client_config_path = get_model_path()
    
    if not predictor_loaded:
        predictor = YOLOPredictor(model_weight_path, client_config_path)
        predictor_loaded = True

    result = predictor.predict_on_url(url)
    print(f"Obscene Result:{result}")

    parent_labels = set()
    child_labels = set()
    violation_label = ""

    if result["is_obscene"]:
        parent_labels, child_labels = get_violation_acc_to_customer_config(
            parent_labels,
            child_labels,
            predictor.client_config,
            result["class_scores"],
            user_id
        )

        if parent_labels and child_labels:
            violation_label = ", ".join(parent_labels)
            return True, violation_label, ", ".join(child_labels), result["class_scores"]

    # Default if no obscene gesture
    return False, "", "", result["class_scores"]

# if __name__ == "__main__":
#     model_path = '/home/mani/Downloads/best.pt'  # Change this to your actual model path
#     predictor = YOLOPredictor(model_path)
    

#     start_time = time.time()

#     image_url = "https://mfwstorage1.blob.core.windows.net/mfw/useast1-media/Input/jayasuryas217@gmail.com/MEDIA/IMAGE/2025-04-01T06:01:46.017521870209500381.jpg"  # Replace with an actual URL
#     result = test_minor_url(predictor, image_url)

#     end_time = time.time()
#     total_time = end_time - start_time
#     print(f"Total time taken: {total_time} seconds")
#     print(result)
