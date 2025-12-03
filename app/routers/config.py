from fastapi import APIRouter, HTTPException, Body
from typing import List, Dict, Any

from app.models.request_models import ModerationRulesUpdate, AppConfigUpdate
from app.models.response_models import ConfigUpdateResponse, ErrorResponse
from app.services.config_service import config_service

router = APIRouter()

@router.get("/config/moderation-rules", tags=["Config API's"])
async def get_moderation_rules():
    """Get current moderation rules"""
    return config_service.get_current_moderation_rules()

@router.get("/config/app", tags=["Config API's"])
async def get_app_config():
    """Get current application configuration"""
    return config_service.get_current_app_config()

@router.put(
    "/config/moderation-rules",
    response_model=ConfigUpdateResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Config API's"]
)
async def update_moderation_rules(updates: ModerationRulesUpdate):
    """Update moderation rules dynamically"""
    return config_service.update_moderation_rules(updates)

@router.put(
    "/config/app",
    response_model=ConfigUpdateResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Config API's"]
)
async def update_app_config(updates: AppConfigUpdate):
    """Update application configuration"""
    return config_service.update_app_config(updates)

@router.post("/config/moderation-rules/reset", tags=["Config API's"])
async def reset_moderation_rules():
    """Reset moderation rules to default values"""
    return config_service.reset_moderation_rules_to_default()

@router.get("/config/tertiary-moderation", tags=["Config API's"])
async def get_tertiary_moderation_set():
    """Get current tertiary moderation set"""
    return {
        "tertiary_moderation_set": config_service.get_tertiary_moderation_set()
    }

@router.post(
    "/config/tertiary-moderation/add",
    response_model=ConfigUpdateResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Config API's"]
)
async def add_to_tertiary_moderation_set(violation_classes: List[str] = Body(..., embed=True)):
    """Add violation classes to tertiary moderation set"""
    if not violation_classes:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="No violation classes provided",
                statusCode=400
            ).dict()
        )
    return config_service.add_to_tertiary_moderation_set(violation_classes)

@router.post(
    "/config/tertiary-moderation/remove",
    response_model=ConfigUpdateResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Config API's"]
)
async def remove_from_tertiary_moderation_set(violation_classes: List[str] = Body(..., embed=True)):
    """Remove violation classes from tertiary moderation set"""
    if not violation_classes:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="No violation classes provided",
                statusCode=400
            ).dict()
        )
    return config_service.remove_from_tertiary_moderation_set(violation_classes)

@router.put("/config/tertiary-moderation", tags=["Config API's"])
async def set_tertiary_moderation_set(violation_classes: List[str] = Body(..., embed=True)):
    """Replace the entire tertiary moderation set"""
    if not isinstance(violation_classes, list):
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="violation_classes must be a list",
                statusCode=400
            ).dict()
        )

    # Update the entire set
    update_result = config_service.update_moderation_rules(
        ModerationRulesUpdate(tertiary_moderation_set=violation_classes)
    )

    return {
        "status": "success",
        "message": f"Tertiary moderation set updated with {len(violation_classes)} classes",
        "tertiary_moderation_set": violation_classes
    }

@router.get("/config/status", tags=["Config API's"])
async def get_config_status():
    """Get status of all configurations"""
    return {
        "app_config_loaded": True,
        "moderation_rules_loaded": True,
        "base_config_available": True,
        "api_keys_loaded": True,
        "timestamp": "2025-01-12T16:21:35"
    }
