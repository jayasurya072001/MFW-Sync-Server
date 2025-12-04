from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class MediaInfo(BaseModel):
    inputMediaURL: str
    type: str = "IMAGE"

class ProcessStatus(BaseModel):
    totalProcessingFeatures: int
    completedProcesses: int
    inProcess: int
    complete: bool
    featureStatus: Dict[str, bool]
    agentRequired: bool = False
    agentComplete: bool = False
    agentStatus: Optional[str] = None

class EventLogEntry(BaseModel):
    webFeatureKey: str
    eventId: str
    processingStartTime: Optional[str] = None
    processingEndTime: Optional[str] = None
    report: Dict[str, Any]

class ModerationResponse(BaseModel):
    mediaId: str
    userId: str
    orgId: str
    safe: bool
    requestType: str = "URL"
    eventStartTime: str
    eventEndTime: str
    eventLog: Dict[str, EventLogEntry]
    processStatus: ProcessStatus
    media: MediaInfo

class ErrorResponse(BaseModel):
    status: str = "error"
    message: str
    statusCode: int

class ModelUploadResponse(BaseModel):
    status: str
    message: str
    model_name: str
    uploaded_at: datetime

class ConfigUpdateResponse(BaseModel):
    status: str
    message: str
    updated_fields: List[str]

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str = "1.0.0"
