import json
import uuid
import time
from typing import Dict, List, Any, Optional
from datetime import datetime

from app.services.secondaryModeration import call_moderation_api, call_obscene_api, call_aigen_api, call_disturbing_api
from app.config import get_app_config, get_moderation_rules, update_moderation_rules
from app.core.kafka_client import kafka_client
from app.services.moderation_service import moderation_service

class EventProcessor:
    def __init__(self):
        self.config = get_app_config()
        self.moderation_rules = get_moderation_rules()

    def is_nude(self, mfw_event: Dict[str, Any]) -> bool:
        return mfw_event['processStatus']['featureStatus'].get('Nudity', False)

    def is_obscene_gesture(self, mfw_event: Dict[str, Any]) -> bool:
        return mfw_event['processStatus']['featureStatus'].get('ObsceneGesture', False)

    def is_aigenerated(self, mfw_event: Dict[str, Any]) -> bool:
        return mfw_event['processStatus']['featureStatus'].get('AIGeneratedImage', False)

    def is_disturbing(self, mfw_event: Dict[str, Any]) -> bool:
        return mfw_event['processStatus']['featureStatus'].get('Disturbing', False)

    def any_other_filter_true(self, mfw_event: Dict[str, Any], filter_list: List[str]) -> bool:
        for f in filter_list:
            if f != "Nudity" and mfw_event['processStatus']['featureStatus'].get(f, False):
                return True
        return False

    def get_violation_class_from_event(self, mfw_event: Dict[str, Any], model: str) -> List[str]:
        additional_info = mfw_event['eventLog'][model]['report']['documentReport']['report'].get('AdditionalInfo', "")
        return [item.strip() for item in additional_info.split(",") if item.strip()]

    def identify_strategy(self, subset: List[str], named_supersets: Dict[str, List[str]],
                         name_to_value_map: Dict[str, int]) -> List[int]:
        result = []
        for name, superset in named_supersets.items():
            if set(subset) & set(superset):
                result.append(name_to_value_map.get(name))
        return result

    def use_strategy_obscene(self, mfw_event: Dict[str, Any], subset: List[str]) -> Dict[str, Any]:
        user_id = mfw_event.get("userId")
        required = self.moderation_rules.moderation_required.get(user_id, {}).get('ObsceneGesture', False)

        if required and self.check_secondary(subset):
            image_url = self.extract_image_url(mfw_event)
            is_violation, violation_message, status_code = call_obscene_api(image_url, self.config)
            return self.update_feature_status(mfw_event, "ObsceneGesture", is_violation, violation_message, status_code)
        return mfw_event

    def use_strategy_aigen(self, mfw_event: Dict[str, Any]) -> Dict[str, Any]:
        user_id = mfw_event.get("userId")
        required = self.moderation_rules.moderation_required.get(user_id, {}).get('AIGeneratedImage', False)

        if required:
            image_url = self.extract_image_url(mfw_event)
            is_violation, violation_message, status_code = call_aigen_api(image_url)
            return self.update_feature_status(mfw_event, "AIGeneratedImage", is_violation, violation_message, status_code)
        return mfw_event

    def use_strategy_disturbing(self, mfw_event: Dict[str, Any]) -> Dict[str, Any]:
        user_id = mfw_event.get("userId")
        required = self.moderation_rules.moderation_required.get(user_id, {}).get('Disturbing', False)

        if required:
            image_url = self.extract_image_url(mfw_event)
            is_violation, violation_message, status_code = call_disturbing_api(image_url, self.config)
            return self.update_feature_status(mfw_event, "Disturbing", is_violation, violation_message, status_code)
        return mfw_event

    def check_secondary(self, subset: List[str]) -> bool:
        return any(sub in self.moderation_rules.obscene_gesture_set for sub in subset)

    def extract_image_url(self, mfw_event: Dict[str, Any]) -> str:
        return mfw_event['media'].get('inputMediaURL', "")

    def update_feature_status(self, mfw_event: Dict[str, Any], feature_name: str,
                            is_violation: bool, violation_message: str, status_code: str) -> Dict[str, Any]:
        # Update feature status
        mfw_event['processStatus']['featureStatus'][feature_name] = is_violation

        # Update status codes
        status_codes = mfw_event['eventLog'][feature_name]['report']['documentReport']['statusCode']
        if is_violation:
            status_codes.append(self.config.advance_positive_status_code)
        else:
            status_codes.append(self.config.advance_negative_status_code)

        # Update report
        report = mfw_event['eventLog'][feature_name]['report']['documentReport']
        report['report'] = {
            "ViolationMessage": violation_message,
            "AdditionalInfo": ""
        }

        if status_code:
            status_codes.append(status_code)

        return mfw_event

    def use_strategy(self, mfw_event: Dict[str, Any], subset: List[str],
                    filter_list: List[str]) -> tuple[Dict[str, Any], bool]:
        named_supersets = {
            "set1": self.moderation_rules.secondary_moderation_set,
            "set2": self.moderation_rules.tertiary_moderation_set
        }
        name_to_value_map = {"set1": 1, "set2": 2}

        matches = self.identify_strategy(subset, named_supersets, name_to_value_map)

        if matches:
            match = matches[0]  # Take first match
            if match == 1:
                return self.secondary_moderation(mfw_event), False
            elif match == 2:
                return self.call_advance_moderation(mfw_event, filter_list), True
        else:
            return mfw_event, False

    def secondary_moderation(self, mfw_event: Dict[str, Any]) -> Dict[str, Any]:
        image_url = self.extract_image_url(mfw_event)
        result = call_moderation_api(image_url, self.config)
        mfw_event['processStatus']['featureStatus']['Nudity'] = result

        if result:
            mfw_event['eventLog']['Nudity']['report']['documentReport']['statusCode'].append(
                self.config.advance_positive_status_code
            )
        else:
            violation_message = mfw_event['eventLog']['Nudity']['report']['documentReport']['report'].get('ViolationMessage', '')
            if violation_message:
                mfw_event['eventLog']['Nudity']['report']['documentReport']['report']['ViolationMessage'] = ""
            mfw_event['eventLog']['Nudity']['report']['documentReport']['statusCode'].append(
                self.config.advance_negative_status_code
            )

        return mfw_event

    def call_advance_moderation(self, mfw_event: Dict[str, Any], filter_list: List[str]) -> Dict[str, Any]:
        mfw_event['processStatus']['agentRequired'] = True
        mfw_event['processStatus']['agentComplete'] = False

        correlation_id = str(uuid.uuid4())
        user_id = mfw_event.get('userId', "")

        # Prepare advance moderation check
        check_filters = {}
        for filter_name in filter_list:
            check_filters[filter_name] = mfw_event['processStatus']['featureStatus'].get(filter_name, False)

        message = {
            "correlationId": correlation_id,
            "responseTopic": self.config.response_topics,
            "advanceModerationCheck": check_filters,
            "subscribedFilters": filter_list,
            "mfwEvent": mfw_event
        }

        # Send to Kafka
        if kafka_client.send_message(self.config.request_topics, message):
            print(f"Unsafe content detected for user {user_id}, sent to topic {self.config.request_topics}")

            # Wait for response
            response = kafka_client.wait_for_response(correlation_id, self.config.response_timeout)

            if response:
                # Update MFW event with human moderation results
                updated_event = response.get("response", {}).get("mfwEvent", {})
                if updated_event:
                    updated_event['timedOut'] = False
                    updated_event['processStatus']['agentRequired'] = True
                    updated_event['processStatus']['agentComplete'] = True
                    updated_event['processStatus']['agentStatus'] = "0"
                    updated_event["_id"] = updated_event["mediaId"]
                    return updated_event
        else:
            print(f"Failed to send advance moderation request for user {user_id}")

        # Timeout or failure
        mfw_event['timedOut'] = True
        mfw_event['processStatus']['agentStatus'] = "1"
        return mfw_event

    def process_mfw_event(self, mfw_event: Dict[str, Any], filter_list: List[str]) -> Dict[str, Any]:
        """Main event processing logic"""
        moderation_sent = False

        # Handle obscene gesture
        if self.is_obscene_gesture(mfw_event):
            subset = self.get_violation_class_from_event(mfw_event, "ObsceneGesture")
            mfw_event = self.use_strategy_obscene(mfw_event, subset)

        # Handle AI generated
        if self.is_aigenerated(mfw_event):
            mfw_event = self.use_strategy_aigen(mfw_event)

        # Handle disturbing
        if self.is_disturbing(mfw_event):
            mfw_event = self.use_strategy_disturbing(mfw_event)

        # Handle nudity with strategy
        if self.is_nude(mfw_event):
            subset = self.get_violation_class_from_event(mfw_event, "Nudity")
            mfw_event, advance_sent = self.use_strategy(mfw_event, subset, filter_list)
            moderation_sent = advance_sent
            return mfw_event

        # Handle other violations
        if not moderation_sent and self.any_other_filter_true(mfw_event, filter_list):
            print("Other violation detected — forwarding to AdvanceModeration")
            return self.call_advance_moderation(mfw_event, filter_list)

        return mfw_event

# Global instance
event_processor = EventProcessor()
