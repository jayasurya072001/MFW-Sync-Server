import uuid
import random
import requests
from datetime import datetime
from typing import List, Dict, Any
from urllib.parse import urlparse
import os
import json
import shutil


from app.config import get_app_config

client_custom_model_config_url = "https://enterprise-mediafirewallbusiness.millionvisions.ai/customerModelCustomization/{}/active-subcategories/all/reverse"

def get_current_timestamp() -> str:
    """Get current timestamp in ISO format"""
    return datetime.now().isoformat()

def generate_event_id(user_id: str, feature_key: str) -> str:
    """Generate a unique event ID for a specific feature"""
    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S:%f")
    random_num = str(uuid.uuid4().int)[:4]
    return f"V{random_num}_{user_id}_URL_{random.randint(10, 99999)}_{feature_key}_{timestamp}"

def generate_media_id(user_id: str) -> str:
    """Generate a unique media ID"""
    return f"V{str(uuid.uuid4().int)[:12]}_{user_id}_URL_{random.randint(10, 99999)}"

def is_valid_url(url: str) -> bool:
    """Check if URL is valid and accessible"""
    try:
        # First try HEAD request
        response = requests.head(url, timeout=2)
        if response.status_code in [200, 201, 202]:
            return True
    except requests.RequestException:
        pass

    try:
        # Fallback to GET request
        response = requests.get(url, timeout=3)
        if response.status_code in [200, 201]:
            return True
        # Handle rate limiting
        elif response.status_code == 429:
            import time
            time.sleep(0.2)
            response = requests.get(url, timeout=3)
            return response.status_code in [200, 201]
    except requests.RequestException:
        pass

    return False

def extract_required_fields(input_data: dict, required_fields: List[str], media_fields: List[str]) -> Dict[str, Any]:
    """Extract required fields from input data"""
    result = {}
    for key in required_fields:
        if key in input_data:
            if key == "media" and isinstance(input_data[key], dict):
                # Only include specific subfields from 'media'
                result[key] = {subkey: input_data[key][subkey]
                               for subkey in media_fields
                               if subkey in input_data[key]}
            else:
                result[key] = input_data[key]
    return result

def clean_up_eventLog(data, fields_to_remove: List[str]):
    """Clean up event log by removing specified fields"""
    if isinstance(data, dict):
        return {
            k: clean_up_eventLog(v, fields_to_remove)
            for k, v in data.items()
            if k not in fields_to_remove
        }
    elif isinstance(data, list):
        return [clean_up_eventLog(item, fields_to_remove) for item in data]
    else:
        return data

def get_private_ip() -> str:
    """Get private IP address"""
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"


def get_violation_acc_to_customer_config(parent_labels,child_labels,client_custom_model_config_json,predicted_labels,user_id):
        
    config = next((c for c in client_custom_model_config_json if c.get('customerId') == user_id), 
                  next((c for c in client_custom_model_config_json if c.get('customerId') == 'default'), None))
    if config:
        categories = config.get('categories', {})
        parent_labels.update(categories[pred] for pred in predicted_labels if pred in categories)
        child_labels.update(pred for pred in predicted_labels if pred in categories)
                                   
    return parent_labels, child_labels


def load_client_custom_model_config_json(url, filename):
    """
    1. Try loading from local file.
    2. If file missing or empty, call API.
    3. Save API response to local file.
    """
    # 1. Try local file first
    local_config = load_client_config_from_local_file(filename)
    if local_config:   # Non-empty dict
        return local_config

    # 2. Call API because local file is missing/empty
    try:
        response = requests.get(url)
        response.raise_for_status()
        config_json = response.json()

        # 3. Save to file
        with open(filename, 'w') as file:
            json.dump(config_json, file, indent=2)

        return config_json

    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch API config: {e}")
        return {}  # Return empty if both fail


def load_client_config_from_local_file(filename):
    print(f"checking file name for {filename}")
    """
    Returns parsed JSON if file exists & not empty.
    """
    if os.path.exists(filename):
        try:
            with open(filename, 'r') as file:
                data = json.load(file)
                if data:  # Not empty
                    return data
        except Exception as e:
            print(f"[ERROR] Failed reading local file {filename}: {e}")

    return {}  # Empty dict means fallback required


def load_client_config(model, file_name):
    request_url = client_custom_model_config_url.format(model)
    return load_client_custom_model_config_json(request_url, file_name)


def download_and_save_file(url: str, path: str, chunk_size: int = 8192):
    """
    Download a file from URL and save it to a target path.
    
    Args:
        url (str): File URL
        path (str): Full destination path including filename
        chunk_size (int): Streaming chunk size for large files
    """
    target_dir = os.path.dirname(path)
    
    print("target dir")
    print(target_dir)
    
    # Ensure directory exists
    os.makedirs(target_dir, exist_ok=True)

    temp_path = f"{path}.part"  # Temporary file path

    try:
        # Stream download
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()

            with open(temp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)

        # Move temp file → final file
        os.replace(temp_path, path)
        print(f"Downloaded: {path}")

    except Exception as e:
        # Cleanup partial file if error
        if os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"❌ Error downloading {url}: {e}")
        raise
    
    
def init_model_files_first_time(model: str, model_config):
    cfg = model_config[model]['default_model_urls']
    save_dir = f"app/core_models/{model}/"
    os.makedirs(save_dir, exist_ok=True)
    for key, url in cfg.items():
        try:
            # Extract filename
            filename = os.path.basename(urlparse(url).path)
            output_path = os.path.join(save_dir, filename)
            # Check if already exists
            if os.path.exists(output_path):
                print(f"✔ {key} file already exists → {output_path}. Skipping download.")
                continue
            # Not present → download
            print(f"⬇ Downloading {key} from {url}")
            download_and_save_file(url, path=output_path)
        except Exception as e:
            print("failed to download "+str(e))
    print("Model initialization complete.")
    
    
def clear_folder(folder_path: str):
    """
    Remove all files and subdirectories inside a folder,
    but keep the folder itself.
    """
    print(f"removing folder content for {folder_path}")
    if not os.path.exists(folder_path):
        return  # folder doesn't exist → nothing to clear

    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)

        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
    
        except Exception as e:
            print(f"⚠️ Could not delete {item_path}: {e}")
    print("Folder clean")
    

def remove_file(file_path: str):
    try:
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.remove(file_path)
        else:
            print(f"file not found on {file_path}")
    except Exception as e:
            print(f"⚠️ Could not delete {file_path}: {e}")
    print(f"File {file_path} deleted")