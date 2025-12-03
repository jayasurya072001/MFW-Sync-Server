from typing import Dict, List, Any
from app.config import (
    update_app_config, update_moderation_rules,
    get_app_config, get_moderation_rules
)
from app.models.request_models import ModerationRulesUpdate, AppConfigUpdate
from app.models.response_models import ConfigUpdateResponse

class ConfigService:
    def __init__(self):
        pass

    def update_moderation_rules(self, updates: ModerationRulesUpdate) -> ConfigUpdateResponse:
        """Update moderation rules dynamically"""
        update_dict = updates.dict(exclude_unset=True)

        if update_dict:
            update_moderation_rules(update_dict)
            updated_fields = list(update_dict.keys())
            return ConfigUpdateResponse(
                status="success",
                message="Moderation rules updated successfully",
                updated_fields=updated_fields
            )
        else:
            return ConfigUpdateResponse(
                status="error",
                message="No fields provided for update",
                updated_fields=[]
            )

    def update_app_config(self, updates: AppConfigUpdate) -> ConfigUpdateResponse:
        """Update application configuration"""
        update_dict = updates.dict(exclude_unset=True)

        if update_dict:
            update_app_config(update_dict)
            updated_fields = list(update_dict.keys())
            return ConfigUpdateResponse(
                status="success",
                message="Application config updated successfully",
                updated_fields=updated_fields
            )
        else:
            return ConfigUpdateResponse(
                status="error",
                message="No fields provided for update",
                updated_fields=[]
            )

    def get_current_moderation_rules(self) -> Dict[str, Any]:
        """Get current moderation rules"""
        rules = get_moderation_rules()
        return rules.dict()

    def get_current_app_config(self) -> Dict[str, Any]:
        """Get current app configuration"""
        config = get_app_config()
        return config.dict()

    def reset_moderation_rules_to_default(self) -> ConfigUpdateResponse:
        """Reset moderation rules to default values"""
        default_rules = {
            "secondary_moderation_set": [],
            "tertiary_moderation_set": [],
            "obscene_gesture_set": [],
            "disturbing_set": [],
            "moderation_required": {}
        }
        update_moderation_rules(default_rules)
        return ConfigUpdateResponse(
            status="success",
            message="Moderation rules reset to defaults",
            updated_fields=list(default_rules.keys())
        )

    def add_to_tertiary_moderation_set(self, violation_classes: List[str]) -> ConfigUpdateResponse:
        """Add violation classes to tertiary moderation set"""
        current_rules = get_moderation_rules()
        current_set = set(current_rules.tertiary_moderation_set)
        new_classes = [cls for cls in violation_classes if cls not in current_set]

        if new_classes:
            updated_set = current_rules.tertiary_moderation_set + new_classes
            update_moderation_rules({"tertiary_moderation_set": updated_set})
            return ConfigUpdateResponse(
                status="success",
                message=f"Added {len(new_classes)} new classes to tertiary moderation set",
                updated_fields=["tertiary_moderation_set"]
            )
        else:
            return ConfigUpdateResponse(
                status="info",
                message="All provided classes already exist in tertiary moderation set",
                updated_fields=[]
            )

    def remove_from_tertiary_moderation_set(self, violation_classes: List[str]) -> ConfigUpdateResponse:
        """Remove violation classes from tertiary moderation set"""
        current_rules = get_moderation_rules()
        updated_set = [cls for cls in current_rules.tertiary_moderation_set
                      if cls not in violation_classes]

        removed_count = len(current_rules.tertiary_moderation_set) - len(updated_set)
        if removed_count > 0:
            update_moderation_rules({"tertiary_moderation_set": updated_set})
            return ConfigUpdateResponse(
                status="success",
                message=f"Removed {removed_count} classes from tertiary moderation set",
                updated_fields=["tertiary_moderation_set"]
            )
        else:
            return ConfigUpdateResponse(
                status="info",
                message="No matching classes found to remove",
                updated_fields=[]
            )

    def get_tertiary_moderation_set(self) -> List[str]:
        """Get current tertiary moderation set"""
        rules = get_moderation_rules()
        return rules.tertiary_moderation_set

# Global service instance
config_service = ConfigService()
