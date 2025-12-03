import time
import concurrent.futures
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from collections import OrderedDict

from app.config import get_app_config, get_moderation_rules, get_base_config, get_api_keys
from app.core.model_registry import model_registry
from app.core.kafka_client import kafka_client
from app.utils.helpers import (
    get_current_timestamp, generate_event_id, generate_media_id,
    extract_required_fields, clean_up_eventLog
)
from app.models.response_models import ModerationResponse, EventLogEntry

# Import existing model functions
# from app.services.inference.nudity_model_test import NudityPredictor
# from app.services.inference.scamster_model_test import ScamsterPredictor
# from app.services.inference.gesture_model_test import obscene_prediction_main
# from app.services.inference.disturbing_model_test import disturbing_prediction_main
# from app.services.inference.aigenerated_model_test import aigenerated_prediction_main
# from app.services.inference.face_match_model_test import engine as facematch_engine

class ModerationService:
    def __init__(self):
        self.config = get_app_config()
        self.moderation_rules = get_moderation_rules()
        self.base_config = get_base_config()
        self.api_keys = get_api_keys()

        # Model function mapping
        # self.model_functions = {
        #     "Nudity": nudity_prediction_main,
        #     # "Scamster": scamster_prediction_main,
        #     # "ObsceneGesture": obscene_prediction_main,
        #     # "Disturbing": disturbing_prediction_main,
        #     # "AIGeneratedImage": aigenerated_prediction_main,
        #     # "FaceMatch": facematch_engine.run
        # }

        # Subscription mappings
        self.subscriptions = {
            "912": "1340827389999274",
            "916": "1340827389999274",
            "abc101": "19393748888374799",
            "surya2001": "19393748888374799",
            "910": "19807865678997658",
            "915": "1340827348602348",
            "917": "12699484193102790",
            "920": "47381062355218670",
            "950": "18164914256390101"
        }

        self.feature_keys_list = {
            "912": "Nudity",
            "916": "AIGeneratedImage",
            "915": "Nudity,Scamster,ObsceneGesture,Disturbing,AIGeneratedImage",
            "abc101": "Nudity,Scamster,ObsceneGesture,Disturbing,AIGeneratedImage",
            "917": "Nudity,ObsceneGesture,Disturbing,AIGeneratedImage",
            "920": "Nudity,ObsceneGesture,AIGeneratedImage",
            "950": "Nudity,ObsceneGesture,AIGeneratedImage",
        }

        self.facematch_feature_keys_list = {
            "912": "FaceMatch",
            "910": "FaceMatch",
            "916": "FaceMatch",
            "915": "FaceMatch",
            "917": "FaceMatch"
        }

    def validate_subscription(self, subscription_id: str, user_id: str) -> bool:
        """Validate subscription ID for user"""
        return self.subscriptions.get(user_id) == subscription_id

    def get_feature_keys(self, user_id: str) -> str:
        """Get feature keys for user"""
        return self.feature_keys_list.get(user_id, "")

    def get_facematch_feature_keys(self, user_id: str) -> str:
        """Get face match feature keys for user"""
        return self.facematch_feature_keys_list.get(user_id, "")

    def process_filters(self, filters: List[str], input_media_url: str, user_id: str,
                       reference_urls: List[str] = None) -> Tuple[Dict[str, bool], Dict[str, EventLogEntry], List[str]]:
        """Process all filters in parallel"""
        feature_status = {feature: False for feature in filters}
        event_log = {}
        matched_urls = []
        
        print("processing filters")

        # Generate event IDs
        for feature in filters:
            event_id = f"{user_id}_{feature}_{int(time.time())}"
            event_log[feature] = {
                "webFeatureKey": feature,
                "eventId": event_id,
                "report":{
                    "documentReport": {
                        "report": {},
                        "statusCode": []
                    }
                }
            }
            
        print(f"event log {event_log}")

        def process_single_filter(feature: str) -> Tuple[str, bool, str, str, List[str]]:
            event_log[feature]['processingStartTime'] = get_current_timestamp()

            try:
                if feature == "FaceMatch":
                    is_unsafe, violation_message, additional_info, urls = model_registry.loaded_models[feature](
                        user_id, input_media_url, reference_urls or []
                    )
                    matched_urls.extend(urls)
                else:
                    is_unsafe, violation_message, additional_info, predictions = model_registry.loaded_models[feature].predict_from_url(
                        input_media_url, user_id
                    )

                feature_status[feature] = is_unsafe
                
                event_log[feature]['processingEndTime'] = get_current_timestamp()
                event_log[feature]['report']['documentReport']['report'] = {
                    "ViolationMessage": violation_message,
                    "AdditionalInfo": additional_info,
                    "Prediction": predictions if feature != "FaceMatch" else {}
                }

                if is_unsafe:
                    event_log[feature]['report']['documentReport']['statusCode'].append(self.config.mfw_positive_status_code)
                else:
                    event_log[feature]['report']['documentReport']['statusCode'].append(self.config.mfw_negative_status_code)
                

                return feature, is_unsafe, violation_message, additional_info, matched_urls

            except Exception as e:
                print(f"Error processing {feature}: {str(e)}")
                event_log[feature]['processingEndTime'] = get_current_timestamp()
                # event_log[feature].report.documentReport.statusCode.append(self.config.mfw_negative_status_code)
                return feature, False, "", "", []

        # Process filters in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(filters)) as executor:
            futures = [executor.submit(process_single_filter, feature) for feature in filters]
            for future in concurrent.futures.as_completed(futures):
                feature, is_unsafe, violation_message, additional_info, urls = future.result()
                if urls:
                    matched_urls.extend(urls)

        return feature_status, event_log, matched_urls

    def create_mfw_event(self, user_id: str, input_media_url: str, filters: List[str],
                        reference_urls: List[str] = None, mode: str = "") -> Dict[str, Any]:
        """Create MFW event payload"""
        media_id = generate_media_id(user_id)
        event_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Process filters
        feature_status, event_log, matched_urls = self.process_filters(
            filters, input_media_url, user_id, reference_urls
        )

        # Determine if content is safe
        is_safe = not any(feature_status.values())
        

        payload = {
            "_id": media_id,
            "mediaId": media_id,
            "userId": user_id,
            "safe": is_safe,
            "requestType": "URL",
            "orgId": user_id,
            "eventStartTime": event_start_time,
            "eventEndTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "eventLog": event_log,
            "processStatus": {
                "totalProcessingFeatures": len(filters),
                "completedProcesses": len(filters),
                "inProcess": 0,
                "complete": True,
                "featureStatus": feature_status,
                "agentRequired": False
            },
            "media": {
                "inputMediaURL": input_media_url,
                "type": "IMAGE"
            },
        }

        if mode == 'QA':
            payload['processStatus']['matchedUrls'] = matched_urls

        return payload

    def send_to_storage_service(self, user_id: str, mfw_event: Dict[str, Any]) -> None:
        """Send MFW event to storage service via Kafka"""
        try:
            kafka_client.send_message(
                "mfw_events_to_save",
                mfw_event
            )
            print(f"MFW sync event sent for {user_id}")
        except Exception as e:
            print(f"Failed to send MFW sync event for {user_id}: {e}")

    def prepare_response(self, mfw_event: Dict[str, Any]) -> ModerationResponse:
        """Prepare final response"""
        # Clean up event log
        fields_to_remove = [
            "processingStartTime", "processingEndTime", "Prediction",
            "exitPoints", "imageUrls", "clipUrls", "statusCode", "referenceUrls"
        ]

        cleaned_event_log = clean_up_eventLog(mfw_event.get('eventLog', {}), fields_to_remove)

        response_data = extract_required_fields(
            mfw_event,
            ["mediaId", "userId", "orgId", "complete", "eventStartTime",
             "eventEndTime", "eventLog", "processStatus", "media", "safe"],
            ["inputMediaURL", "type"]
        )

        response_data['eventLog'] = cleaned_event_log

        return ModerationResponse(**response_data)

# Global service instance
moderation_service = ModerationService()
