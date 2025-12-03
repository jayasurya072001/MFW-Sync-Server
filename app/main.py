from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from contextlib import asynccontextmanager

from app.config import get_app_config
from app.core.metrics import get_metrics
from app.core.kafka_client import kafka_client
from app.routers.moderation import router as moderation_router
from app.routers.models import router as models_router
from app.routers.config import router as config_router
from app.models.response_models import HealthResponse


# Lifespan event handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    config = get_app_config()
    print("🚀 Starting MFW FastAPI Server")
    print(f"📡 Kafka brokers: {config.kafka_broker}")
    print(f"🌐 Port: {config.app_port}")

    # Start Kafka consumer
    # kafka_client.start_consumer(config.response_topics, "mfw-responder")

    yield

    # Shutdown
    kafka_client.close()
    print("🛑 MFW FastAPI Server stopped")

# Create FastAPI app
app = FastAPI(
    title="MFW FastAPI Server",
    description="Media Firewall Content Moderation API with FastAPI",
    version="1.0.0",
    lifespan=lifespan
)

# Include routers
app.include_router(moderation_router)
app.include_router(models_router)
app.include_router(config_router)

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(status="healthy")

# Metrics endpoint
@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return PlainTextResponse(get_metrics())

# Response listener endpoint (for Kafka callbacks)
@app.post("/predict/response")
async def handle_response(request: Request):
    """Handle responses from human moderation"""
    data = await request.json()
    print(f"📨 Received response: {data}")

    # This would be handled by the kafka_client
    # For now, just acknowledge
    return {"status": "received"}

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "MFW FastAPI Server",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics"
    }

if __name__ == "__main__":
    import uvicorn
    config = get_app_config()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=config.app_port,
        reload=True
    )
