import requests
import json
import boto3
from app.config import AppConfig, get_api_keys


api_accounts = get_api_keys()
    
api_index = 0
request_count = 0
MAX_REQUESTS_PER_USER = 490


AWS_FAILURE_CODE = "800"
OPENAI_FAILURE_CODE = "810"
SIGHT_ENGINE_FAILURE_CODE = "820"

 
def call_moderation_api(image_url, config: AppConfig):
    try:
        url = "https://api.openai.com/v1/moderations"
        headers = {
            "Authorization": f"Bearer {config.azure_api}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "omni-moderation-latest",
            "input": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }
            ]
        }
        
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        
        if response.status_code == 200:
            response_api =  response.json().get("results")[0]
            return response_api.get('categories').get('sexual')
        else:
            return False
    except Exception as e:
        print(f"Error calling moderation API: {e}")
        return False
 
def check_for_violation(response):
    moderation_labels = response.get("ModerationLabels")
    violation_message = ""
    is_obscene = False

    if not moderation_labels:
        return is_obscene, violation_message, ""

    labels_list = []

    for label in moderation_labels:
        parent_name = label.get("ParentName", "")
        subcategory_name = label.get("Name", "").strip()

        # # Add to violation message
        # labels_list.append(subcategory_name)

        # Check for Obscene content
        if parent_name in ["Rude Gestures", "Hate Symbols"]:
            is_obscene = True
            labels_list.append(subcategory_name)
            violation_message = ",".join(labels_list)
        
    return is_obscene, violation_message, ""

def call_obscene_api(url, config: AppConfig):
    # Initialize Rekognition client with explicit credentials
    client = boto3.client(
        'rekognition',
        region_name=config.aws_region,
        aws_access_key_id=config.aws_access_key_id,
        aws_secret_access_key=config.aws_secret_access_key
    )

    response = requests.get(url)
    image_bytes = response.content 

    try:
        response = client.detect_moderation_labels(Image={'Bytes': image_bytes})
    except Exception as e:
        print(f"AWS API Failed")
        return False, "", AWS_FAILURE_CODE

    return check_for_violation(response)

def call_disturbing_api(url, config: AppConfig):
    # Initialize Rekognition client with explicit credentials
    client = boto3.client(
        'rekognition',
        region_name=config.aws_region,
        aws_access_key_id=config.aws_access_key_id,
        aws_secret_access_key=config.aws_secret_access_key
    )

    response = requests.get(url)
    image_bytes = response.content 

    try:
        response = client.detect_moderation_labels(Image={'Bytes': image_bytes})
    except Exception as e:
        print(f"AWS API Failed")
        return False, "", AWS_FAILURE_CODE

    return check_for_disturbing_violation(response)

def check_for_disturbing_violation(response):
    moderation_labels = response.get("ModerationLabels")
    violation_message = ""
    is_disturbing = False

    if not moderation_labels:
        return is_disturbing, violation_message, ""

    labels_list = []

    for label in moderation_labels:
        parent_name = label.get("ParentName", "")
        subcategory_name = label.get("Name", "").strip()

        # Add to violation message

        # Check for disturbing content
        if parent_name in ["Visually Disturbing"]:
            is_disturbing = True
            labels_list.append(subcategory_name)
            violation_message = ",".join(labels_list)
    return is_disturbing, violation_message, ""

# Function to switch API user
def switch_api_user():
    global api_index, request_count
    api_index = (api_index + 1) % len(api_accounts)
    request_count = 0
    print(f"Switched to API User {api_accounts[api_index]['api_user']}")

# Extract AI-generated score
def format_result(response):
    try:
        return response.get('type', {}).get('ai_generated')
    except:
        return None

# Convert score to boolean
def extract_output(score):
    if score is not None:
        if(score > 0.5):
            return True, "AI Generated Visuals Detected"
        else:
            False, ""
    return True, "AI Generated Visuals Detected"

def check_aigen_status(response):
    score = format_result(response)
    if score is None:
        return True, "AI Generated Visuals Detected", SIGHT_ENGINE_FAILURE_CODE
    is_ai, violation_message = extract_output(score)
    return is_ai, violation_message, ""

def call_aigen_api(url):
    global request_count
    api_user = api_accounts[api_index]["api_user"]
    api_secret = api_accounts[api_index]["api_secret"]

    params = {
        'models': 'genai',
        'api_user': api_user,
        'api_secret': api_secret,
        'url': url
    }
    try:
        response = requests.get('https://api.sightengine.com/1.0/check.json', params=params)
        request_count += 1
        if request_count >= MAX_REQUESTS_PER_USER or response.status_code == 400:
            switch_api_user()
        response.raise_for_status()
        return check_aigen_status(response.json())
    except requests.RequestException as e:
        print(f"Error sending request for URL {url}: {e}")
        switch_api_user()
        return True, "AI Generated Visuals Detected", SIGHT_ENGINE_FAILURE_CODE