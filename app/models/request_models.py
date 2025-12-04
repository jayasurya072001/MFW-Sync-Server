from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum

class ModerationType(str, Enum):
    URL = "URL"
    IMAGE = "IMAGE"

class ModerationRequest(BaseModel):
    inputMediaURL: str = Field(..., description="URL of the media to moderate")
    subscriptionId: str = Field(..., description="Subscription ID for authentication")
    filters: Optional[List[str]] = Field(None, description="Specific filters to apply")
    mode: Optional[str] = Field("production", description="Mode: QA or production")

class FaceMatchRequest(ModerationRequest):
    referenceURL: List[str] = Field(..., description="Reference image URLs for face matching", max_items=3)

class ModelUploadRequest(BaseModel):
    model_name: str = Field(..., description="Name of the model (nudity, obscene, scamster, etc.)")
    model_type: str = Field(..., description="Type of model file (pt, onnx, etc.)")

class ModerationRulesUpdate(BaseModel):
    secondary_moderation_set: Optional[List[str]] = None
    tertiary_moderation_set: Optional[List[str]] = None
    obscene_gesture_set: Optional[List[str]] = None
    disturbing_set: Optional[List[str]] = None
    moderation_required: Optional[Dict[str, Dict[str, bool]]] = None

class AppConfigUpdate(BaseModel):
    kafka_broker: Optional[List[str]] = None
    app_port: Optional[int] = None
    request_topics: Optional[str] = None
    response_topics: Optional[str] = None
    response_timeout: Optional[int] = None
    face_similarity_threshold: Optional[int] = None
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_region: Optional[str] = None


class FileURLs(BaseModel):
    model_weight_path: Optional[str] = None
    model_metadata_json_path: Optional[str] = None
    model_class_map_path: Optional[str] = None
    model_rev_flat_class_map_path: Optional[str] = None


class ModelUploadRequest(BaseModel):
    model_name: str
    file_urls: Optional[FileURLs] = None