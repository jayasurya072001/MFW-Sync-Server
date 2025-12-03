from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import Dict, Any
import json
from datetime import datetime

from app.core.model_registry import model_registry
from app.models.response_models import ModelUploadResponse, ErrorResponse
from app.models.request_models import ModelUploadRequest
from app.utils.helpers import download_and_save_file, remove_file
from app.config import get_model_paths_config

router = APIRouter()

model_path_config = get_model_paths_config()



# {
#   "model_name": "nudity",
#   "file_urls": {
# "model_weight_path": "https://mediafirewall-media.millionvisions.ai/Model-Weights/nudity_model/flat-darkcyan-train-980/nudity_model.pt", 
# "model_metadata_json_path": "https://mediafirewall-media.millionvisions.ai/Model-Weights/nudity_model/flat-darkcyan-train-980/nudity_model_metadata.json", 
# "model_class_map_path": "https://mediafirewall-media.millionvisions.ai/Model-Weights/nudity_model/flat-darkcyan-train-980/class_map.pkl", 
# "model_rev_flat_class_map_path": "https://mediafirewall-media.millionvisions.ai/Model-Weights/nudity_model/flat-darkcyan-train-980/rev_flat_class_map.pkl"
# }
# }


@router.post("/upload-model", tags=["Models API's"])
async def upload_model_file(request: ModelUploadRequest):
    """Upload a model file and optionally its metadata"""
    try:
        model = request.model_name
        path = f"app/core_models/{model}"
        
        cfg_paths = model_path_config[model]['file_urls']
        
            # --------------------------------------------------
            # wipe the folder completely
            # --------------------------------------------------
        
        if request.file_urls:
            for key, value in request.file_urls.model_dump().items():
                file_path = f"app/core_models/{cfg_paths[key]}"
                remove_file(file_path)
                download_and_save_file(value, file_path)
                
        #refresh
        status, message = model_registry.reload_model_function(model)
        
        if status:
            return ModelUploadResponse(
                status="success",
                message=f"Model {model} uploaded successfully",
                model_name=model,
                uploaded_at=datetime.now()
            )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"Upload failed: {str(e)}",
                statusCode=500
            ).dict()
        )

@router.post("/models/metadata/{model_name}", tags=["Models API's"])
async def upload_model_metadata(
    model_name: str,
    metadata: Dict[str, Any]
):
    """Upload metadata for a model"""
    try:
        if model_registry.upload_model_metadata(model_name, metadata):
            return {
                "status": "success",
                "message": f"Metadata uploaded for {model_name}",
                "model_name": model_name
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    message="Failed to save metadata",
                    statusCode=500
                ).dict()
            )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"Metadata upload failed: {str(e)}",
                statusCode=500
            ).dict()
        )

@router.get("/models/{model_name}", tags=["Models API's"])
async def get_model_info(model_name: str):
    """Get information about a specific model"""
    info = model_registry.get_model_info(model_name)
    if "error" in info:
        raise HTTPException(
            status_code=404,
            detail=ErrorResponse(
                message=info["error"],
                statusCode=404
            ).dict()
        )
    return info

@router.get("/models", tags=["Models API's"])
async def list_models():
    """List all available models"""
    return model_registry.list_models()


@router.post("/models/reload/{model_name}", tags=["Models API's"])
async def reload_model_function(
    model_name: str
):
    """Reload a model function from a Python module"""
    try:
        status, message = model_registry.reload_model_function(model_name)
        if status:
            return {
                "status": "success",
                "message": f"Model function {model_name} reloaded successfully",
                "model_name": model_name
            }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"Model reload failed: {str(e)} and {message}",
                statusCode=500
            ).dict()
        )

@router.get("/models/{model_name}/status", tags=["Models API's"])
async def get_model_status(model_name: str):
    """Check if a model is loaded and available"""
    function = model_registry.get_model_function(model_name)
    if function:
        return {
            "model_name": model_name,
            "status": "loaded",
            "function_available": True
        }
    else:
        return {
            "model_name": model_name,
            "status": "not_loaded",
            "function_available": False
        }
