import json
import os
from dotenv import load_dotenv
from pathlib import Path
from typing import Dict, List, Any
from pydantic import BaseModel

class AppConfig(BaseModel):
    kafka_broker: List[str]
    app_port: int
    request_topics: str
    response_topics: str
    mfw_positive_status_code: str
    mfw_negative_status_code: str
    secondary_positive_status_code: str
    secondary_negative_status_code: str
    advance_positive_status_code: str
    advance_negative_status_code: str
    response_timeout: int
    cleanup_interval: int
    ttl_buffer: int
    ttl_cleanup_window: int
    face_similarity_threshold: int
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str
    azure_api: str

class ModerationRules(BaseModel):
    secondary_moderation_set: List[str]
    tertiary_moderation_set: List[str]
    obscene_gesture_set: List[str]
    disturbing_set: List[str]
    moderation_required: Dict[str, Dict[str, bool]]

class ConfigManager:
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)

        # File paths
        self.app_config_path = self.config_dir / "app_config.json"
        self.moderation_rules_path = self.config_dir / "moderation_rules.json"
        self.base_config_path = self.config_dir / "base_config.json"
        self.api_keys_path = self.config_dir / "api_keys.json"
        self.strategy_path = self.config_dir / "strategy_config.json"
        self.models_path = self.config_dir / "model_paths.json"

        # Load configurations
        self.app_config = self._load_app_config()
        self.moderation_rules = self._load_moderation_rules()
        self.base_config = self._load_json_file(self.base_config_path)
        self.api_keys = self._load_json_file(self.api_keys_path)
        self.strategy_config = self._load_json_file(self.strategy_path)
        self.models_path_config = self._load_json_file(self.models_path)

    def _load_app_config(self) -> AppConfig:
        # Loads variables from .env file (if exists)
        load_dotenv()

        return AppConfig(
            kafka_broker=os.getenv("KAFKA_BROKER", "localhost:9093").split(","),
            app_port=int(os.getenv("APP_PORT", 8000)),
            request_topics=os.getenv("REQUEST_TOPICS", "912_Req_1"),
            response_topics=os.getenv("RESPONSE_TOPICS", "http://localhost:8000/predict/response"),
            mfw_positive_status_code=os.getenv("MFW_POSITIVE_STATUS_CODE", "1188"),
            mfw_negative_status_code=os.getenv("MFW_NEGATIVE_STATUS_CODE", "2299"),
            secondary_positive_status_code=os.getenv("SECONDARY_POSITIVE_STATUS_CODE", "1155"),
            secondary_negative_status_code=os.getenv("SECONDARY_NEGATIVE_STATUS_CODE", "2266"),
            advance_positive_status_code=os.getenv("ADVANCE_POSITIVE_STATUS_CODE", "1133"),
            advance_negative_status_code=os.getenv("ADVANCE_NEGATIVE_STATUS_CODE", "2244"),
            response_timeout=int(os.getenv("RESPONSE_TIMEOUT", 25)),
            cleanup_interval=int(os.getenv("CLEANUP_INTERVAL", 5)),
            ttl_buffer=int(os.getenv("TTL_BUFFER", 5)),
            ttl_cleanup_window=int(os.getenv("TTL_CLEANUP_WINDOW", 250)),
            face_similarity_threshold=int(os.getenv("FACE_SIMILARITY_THRESHOLD", 80)),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", ""),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", ""),
            aws_region=os.getenv("AWS_REGION", "us-east-1"),
            azure_api=os.getenv("AZURE_API", "")
        )

    def _load_moderation_rules(self) -> ModerationRules:
        if self.moderation_rules_path.exists():
            with open(self.moderation_rules_path, 'r') as f:
                data = json.load(f)
            return ModerationRules(**data)
        else:
            # Default moderation rules
            default_rules = ModerationRules(
                secondary_moderation_set=[],
                tertiary_moderation_set=[],
                obscene_gesture_set=[],
                disturbing_set=[],
                moderation_required={}
            )
            self._save_moderation_rules(default_rules)
            return default_rules

    def _load_json_file(self, file_path: Path) -> Dict[str, Any]:
        if file_path.exists():
            with open(file_path, 'r') as f:
                return json.load(f)
        return {}

    def _save_app_config(self, config: AppConfig):
        with open(self.app_config_path, 'w') as f:
            json.dump(config.dict(), f, indent=2)

    def _save_moderation_rules(self, rules: ModerationRules):
        with open(self.moderation_rules_path, 'w') as f:
            json.dump(rules.dict(), f, indent=2)

    def update_app_config(self, updates: Dict[str, Any]):
        """Update app config and persist to file"""
        config_dict = self.app_config.dict()
        config_dict.update(updates)
        self.app_config = AppConfig(**config_dict)
        self._save_app_config(self.app_config)

    def update_moderation_rules(self, updates: Dict[str, Any]):
        """Update moderation rules and persist to file"""
        rules_dict = self.moderation_rules.dict()
        rules_dict.update(updates)
        self.moderation_rules = ModerationRules(**rules_dict)
        self._save_moderation_rules(self.moderation_rules)

    def get_app_config(self) -> AppConfig:
        return self.app_config

    def get_moderation_rules(self) -> ModerationRules:
        return self.moderation_rules

    def get_base_config(self) -> Dict[str, Any]:
        return self.base_config
    
    def get_strategy_config(self) -> Dict[str, Any]:
        return self.strategy_config
    
    def get_model_path_config(self) -> Dict[str, Any]:
        return self.models_path_config

    def get_api_keys(self) -> Dict[str, Any]:
        return self.api_keys

# Global config manager instance
config_manager = ConfigManager()

# Convenience functions
def get_app_config() -> AppConfig:
    return config_manager.get_app_config()

def get_moderation_rules() -> ModerationRules:
    return config_manager.get_moderation_rules()

def get_base_config() -> Dict[str, Any]:
    return config_manager.get_base_config()

def get_strategy_config() -> Dict[str, Any]:
    return config_manager.get_strategy_config()

def get_model_paths_config() -> Dict[str, Any]:
    return config_manager.get_model_path_config()

def get_api_keys() -> Dict[str, Any]:
    return config_manager.get_api_keys()

def update_app_config(updates: Dict[str, Any]):
    config_manager.update_app_config(updates)

def update_moderation_rules(updates: Dict[str, Any]):
    config_manager.update_moderation_rules(updates)
