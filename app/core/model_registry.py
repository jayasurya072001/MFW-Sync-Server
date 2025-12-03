import os
import json
import importlib
import inspect 
from pathlib import Path
from typing import Dict, Any, Callable, Optional
from datetime import datetime



# Import existing model functions
model_modules = {
    "Nudity": "app.services.inference.nudity_model_test"
}

class ModelRegistry:
    def __init__(self, models_dir: str = "app/core_models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.loaded_models = {}
        self.model_functions = {}
        self._load_existing_models()

    def _load_existing_models(self):
        """Load existing model implementations"""
        
        
        for model_name, module_name in model_modules.items():
            try:
                # Try to import the module
                module = importlib.import_module(module_name)
                predictor_instance = getattr(module, f"{model_name.capitalize()}Predictor", None)
                if predictor_instance:
                    self.loaded_models[model_name] = predictor_instance()
            except ImportError as e:
                print(f"Could not import {module_name}")

    def get_model_function(self, model_name: str) -> Optional[Callable]:
        """Get the main prediction function for a model"""
        return self.model_functions.get(model_name)

    def upload_model_file(self, model_name: str, file_content: bytes, filename: str) -> bool:
        """Upload and save a model file"""
        model_dir = self.models_dir / model_name
        model_dir.mkdir(exist_ok=True)

        file_path = model_dir / filename
        try:
            with open(file_path, 'wb') as f:
                f.write(file_content)
            print(f"Uploaded model file: {file_path}")
            return True
        except Exception as e:
            print(f"Error uploading model file: {e}")
            return False

    def upload_model_metadata(self, model_name: str, metadata: Dict[str, Any]) -> bool:
        """Upload model metadata JSON"""
        model_dir = self.models_dir / model_name
        model_dir.mkdir(exist_ok=True)

        metadata_path = model_dir / f"{model_name}_model_metadata.json"
        try:
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Uploaded metadata for {model_name}")
            return True
        except Exception as e:
            print(f"Error uploading metadata: {e}")
            return False

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a model"""
        model_dir = self.models_dir / model_name
        if not model_dir.exists():
            return {"error": "Model not found"}

        info = {
            "name": model_name,
            "files": [],
            "metadata": {},
            "last_modified": None
        }

        # List files
        for file_path in model_dir.glob("*"):
            if file_path.is_file():
                info["files"].append({
                    "name": file_path.name,
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                })

        # Load metadata
        metadata_path = model_dir / f"{model_name}_model_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    info["metadata"] = json.load(f)
            except Exception as e:
                info["metadata"] = {"error": str(e)}

        return info

    def list_models(self) -> Dict[str, Any]:
        """List all available models"""
        models = {}
        for model_dir in self.models_dir.iterdir():
            if model_dir.is_dir():
                models[model_dir.name] = self.get_model_info(model_dir.name)
        return models

    def reload_model_function(self, model_name: str) -> bool:
        """Reload a model function from a Python module"""
        try:
            if model_name in self.loaded_models:
                self.loaded_models[model_name] = None
                
            try:
                # Try to import the module
                module = importlib.import_module(model_modules[model_name])
                predictor_instance = getattr(module, f"{model_name.capitalize()}Predictor", None)
                if predictor_instance:
                    self.loaded_models[model_name] = predictor_instance()
                    return True, "Sucessfully loaded"
                
            except ImportError as e:
                print(f"Could not import {model_modules[model_name.lower()]}")
                return False, f"Failed to load model {model_name} due to {str(e)}"

        except Exception as e:
            print(f"Error reloading model {model_name}: {e}")
            return False, f"Failed to load model {model_name} due to {str(e)}"

# Global model registry instance
model_registry = ModelRegistry()
