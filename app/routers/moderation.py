from fastapi import APIRouter, HTTPException, Query, Request
from typing import List, Optional

from app.models.request_models import ModerationRequest, FaceMatchRequest
from app.models.response_models import ModerationResponse, ErrorResponse
from app.services.moderation_service import moderation_service
from app.services.event_processor import event_processor
from app.utils.helpers import is_valid_url
from app.core.metrics import REQUEST_COUNT, REQUEST_LATENCY

router = APIRouter()

@router.post(
    "/mfw/sync/moderation/{user_id}/url",
    response_model=ModerationResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Moderation API's"]
)
@REQUEST_LATENCY.time()
def moderate_url(
    user_id: str,
    request: Request,
    inputMediaURL: str = Query(..., description="URL of the media to moderate"),
    subscriptionId: str = Query(..., description="Subscription ID for authentication"),
    filters: Optional[List[str]] = Query(None, description="Specific filters to apply"),
    mode: Optional[str] = Query("production", description="Mode: QA or production")
):
    """Moderate a URL for content violations"""
    REQUEST_COUNT.inc()

    # Validate subscription
    if not moderation_service.validate_subscription(subscriptionId, user_id):
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="Invalid Subscription ID provided",
                statusCode=400
            ).dict()
        )

    # Validate URL
    if not is_valid_url(inputMediaURL):
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="URL is not valid or accessible",
                statusCode=400
            ).dict()
        )

    # Get feature keys for user
    feature_keys = moderation_service.get_feature_keys(user_id)
    if not feature_keys:
        raise HTTPException(
            status_code=403,
            detail=ErrorResponse(
                message="Filters are not subscribed for the user",
                statusCode=403
            ).dict()
        )

    try:
        # Parse filters
        filter_list = [f.strip() for f in feature_keys.split(',') if f.strip()]

        # Create MFW event
        mfw_event = moderation_service.create_mfw_event(
            user_id, inputMediaURL, filter_list, mode=mode
        )

        # Process event through multi-tier moderation
        processed_event = event_processor.process_mfw_event(mfw_event, filter_list)

        # Send to storage service
        moderation_service.send_to_storage_service(user_id, processed_event)

        # Prepare response
        response = moderation_service.prepare_response(processed_event)

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"An error occurred while processing the request: {str(e)}",
                statusCode=500
            ).dict()
        )

@router.post(
    "/mfw/sync/moderation/{user_id}/url/facematch",
    response_model=ModerationResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Moderation API's"]
)
def moderate_url_with_facematch(
    user_id: str,
    request: Request,
    inputMediaURL: str = Query(..., description="URL of the media to moderate"),
    referenceURL: List[str] = Query(..., description="Reference image URLs for face matching"),
    subscriptionId: str = Query(..., description="Subscription ID for authentication"),
    mode: Optional[str] = Query("production", description="Mode: QA or production")
):
    """Moderate a URL with face matching against reference images"""
    REQUEST_COUNT.inc()

    # Validate subscription
    if not moderation_service.validate_subscription(subscriptionId, user_id):
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="Invalid Subscription ID provided",
                statusCode=400
            ).dict()
        )

    # Validate reference URLs limit
    if len(referenceURL) > 3:
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="Too many reference URLs provided. Maximum allowed is 3.",
                statusCode=400
            ).dict()
        )

    # Validate input URL
    if not is_valid_url(inputMediaURL):
        raise HTTPException(
            status_code=400,
            detail=ErrorResponse(
                message="Input URL is not valid or accessible",
                statusCode=400
            ).dict()
        )

    # Validate reference URLs
    for url in referenceURL:
        if not is_valid_url(url):
            raise HTTPException(
                status_code=400,
                detail=ErrorResponse(
                    message=f"Reference URL is not valid or accessible: {url}",
                    statusCode=400
                ).dict()
            )

    # Get face match feature keys for user
    feature_keys = moderation_service.get_facematch_feature_keys(user_id)
    if not feature_keys:
        raise HTTPException(
            status_code=403,
            detail=ErrorResponse(
                message="Face match filters are not subscribed for the user",
                statusCode=403
            ).dict()
        )

    try:
        # Parse filters
        filter_list = [f.strip() for f in feature_keys.split(',') if f.strip()]

        # Create MFW event with face matching
        mfw_event = moderation_service.create_mfw_event(
            user_id, inputMediaURL, filter_list, referenceURL, mode
        )

        # Add reference URLs to event log for FaceMatch
        if "FaceMatch" in mfw_event.get("eventLog", {}):
            mfw_event["eventLog"]["FaceMatch"]["report"]["documentReport"]["referenceUrls"] = referenceURL

        # Check if face match found
        face_match_status = mfw_event["processStatus"]["featureStatus"].get("FaceMatch", False)

        if not face_match_status:
            # Send to storage and return response
            moderation_service.send_to_storage_service(user_id, mfw_event)
            response = moderation_service.prepare_response(mfw_event)
            return response

        # Process through advance moderation for face matching
        processed_event = event_processor.call_advance_moderation(mfw_event, filter_list)
        moderation_service.send_to_storage_service(user_id, processed_event)
        response = moderation_service.prepare_response(processed_event)

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"An error occurred while processing the request: {str(e)}",
                statusCode=500
            ).dict()
        )
