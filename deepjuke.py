# #!/usr/bin/env python3
“””
Luxury Car Classification Service - Production Ready

A streamlined, production-ready service for luxury car classification
optimized for deployment and real-world usage.
“””

import os
import sys
import logging
from pathlib import Path
import json
import time
from datetime import datetime
import hashlib
import asyncio
from typing import Dict, List, Optional, Tuple, Any
import multiprocessing as mp

# Core ML libraries

import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Production libraries

import mlflow
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import redis
from celery import Celery
import boto3
from prometheus_client import Counter, Histogram, generate_latest
import structlog

# Configuration and enums

from enum import Enum
from dataclasses import dataclass, asdict
from pydantic import BaseModel

# Configure structured logging

logging.basicConfig(level=logging.INFO)
logger = structlog.get_logger()

# Metrics for monitoring

PREDICTION_COUNTER = Counter(‘predictions_total’, ‘Total predictions made’, [‘model_version’, ‘class’])
PREDICTION_LATENCY = Histogram(‘prediction_duration_seconds’, ‘Time spent on predictions’)
ERROR_COUNTER = Counter(‘errors_total’, ‘Total errors’, [‘error_type’])

class ModelArchitecture(Enum):
EFFICIENTNETV2B0 = “efficientnetv2-b0”
MOBILENETV3 = “mobilenetv3”

class OptimizationStrategy(Enum):
ADAMW = “adamw”
ADAM = “adam”

class AugmentationLevel(Enum):
LIGHT = “light”
MEDIUM = “medium”
HEAVY = “heavy”

@dataclass
class ServiceConfig:
“”“Production service configuration”””
# Model settings
model_path: str = “models/luxury_car_classifier”
model_version: str = “1.0.0”
input_size: Tuple[int, int] = (224, 224)
batch_size: int = 32

```
# Service settings
host: str = "0.0.0.0"
port: int = 8000
workers: int = 4
max_file_size: int = 10 * 1024 * 1024  # 10MB
allowed_extensions: List[str] = None

# Performance settings
use_gpu: bool = True
enable_caching: bool = True
cache_ttl: int = 3600  # 1 hour

# Monitoring
enable_metrics: bool = True
enable_mlflow: bool = True
log_level: str = "INFO"

def __post_init__(self):
    if self.allowed_extensions is None:
        self.allowed_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
```

class PredictionRequest(BaseModel):
“”“API request model”””
image_url: Optional[str] = None
explain: bool = False
confidence_threshold: float = 0.5

class PredictionResponse(BaseModel):
“”“API response model”””
prediction: str
confidence: float
is_luxury: bool
probabilities: Dict[str, float]
processing_time: float
model_version: str
explanation: Optional[Dict] = None

class LuxuryCarService:
“”“Production-ready luxury car classification service”””

```
def __init__(self, config: ServiceConfig):
    self.config = config
    self.model = None
    self.class_names = ['standard', 'luxury']
    self.cache = None
    self.s3_client = None
    
    # Initialize components
    self._setup_logging()
    self._setup_gpu()
    self._setup_cache()
    self._setup_storage()
    self._load_model()

def _setup_logging(self):
    """Configure structured logging"""
    logging.getLogger().setLevel(getattr(logging, self.config.log_level))
    logger.info("Logging configured", level=self.config.log_level)

def _setup_gpu(self):
    """Configure GPU settings"""
    if self.config.use_gpu:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                # Set mixed precision
                tf.keras.mixed_precision.set_global_policy('mixed_float16')
                logger.info("GPU configured with mixed precision", gpu_count=len(gpus))
            except RuntimeError as e:
                logger.warning("GPU setup failed", error=str(e))
        else:
            logger.info("No GPU available, using CPU")

def _setup_cache(self):
    """Setup Redis cache for predictions"""
    if self.config.enable_caching:
        try:
            self.cache = redis.Redis(
                host=os.getenv('REDIS_HOST', 'localhost'),
                port=int(os.getenv('REDIS_PORT', 6379)),
                decode_responses=True
            )
            self.cache.ping()
            logger.info("Redis cache connected")
        except Exception as e:
            logger.warning("Cache setup failed", error=str(e))
            self.cache = None

def _setup_storage(self):
    """Setup S3 for model storage"""
    try:
        self.s3_client = boto3.client('s3')
        logger.info("S3 client initialized")
    except Exception as e:
        logger.warning("S3 setup failed", error=str(e))

def _load_model(self):
    """Load the trained model"""
    try:
        if Path(self.config.model_path).exists():
            self.model = tf.keras.models.load_model(self.config.model_path)
            logger.info("Model loaded from local path", path=self.config.model_path)
        else:
            # Try to download from S3 or MLflow
            self._download_model()
            self.model = tf.keras.models.load_model(self.config.model_path)
        
        # Warm up the model
        self._warmup_model()
        logger.info("Model ready for inference", version=self.config.model_version)
        
    except Exception as e:
        logger.error("Model loading failed", error=str(e))
        raise RuntimeError(f"Failed to load model: {e}")

def _download_model(self):
    """Download model from remote storage"""
    # This would download from S3 or MLflow registry
    logger.info("Model download not implemented - using local model")
    pass

def _warmup_model(self):
    """Warm up model with dummy prediction"""
    dummy_input = np.random.random((1, *self.config.input_size, 3)).astype(np.float32)
    _ = self.model.predict(dummy_input, verbose=0)
    logger.info("Model warmed up")

def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
    """Preprocess image for model input"""
    # Resize image
    if image.shape[:2] != self.config.input_size:
        image = cv2.resize(image, self.config.input_size)
    
    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Apply EfficientNet preprocessing
    image = tf.keras.applications.efficientnet_v2.preprocess_input(image * 255.0)
    
    return image

def _get_cache_key(self, image_data: bytes) -> str:
    """Generate cache key for image"""
    return hashlib.md5(image_data).hexdigest()

def _get_from_cache(self, cache_key: str) -> Optional[Dict]:
    """Get prediction from cache"""
    if not self.cache:
        return None
    
    try:
        cached = self.cache.get(f"prediction:{cache_key}")
        if cached:
            return json.loads(cached)
    except Exception as e:
        logger.warning("Cache read failed", error=str(e))
    
    return None

def _save_to_cache(self, cache_key: str, result: Dict):
    """Save prediction to cache"""
    if not self.cache:
        return
    
    try:
        self.cache.setex(
            f"prediction:{cache_key}",
            self.config.cache_ttl,
            json.dumps(result, default=str)
        )
    except Exception as e:
        logger.warning("Cache write failed", error=str(e))

def _generate_explanation(self, image: np.ndarray) -> Dict:
    """Generate Grad-CAM explanation"""
    try:
        # Find the last convolutional layer
        last_conv_layer = None
        for layer in reversed(self.model.layers):
            if len(layer.output_shape) == 4:
                last_conv_layer = layer
                break
        
        if last_conv_layer is None:
            return {"error": "No convolutional layer found"}
        
        # Create gradient model
        grad_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[last_conv_layer.output, self.model.output]
        )
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(np.expand_dims(image, 0))
            loss = predictions[:, np.argmax(predictions[0])]
        
        # Calculate Grad-CAM
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return {
            "gradcam_generated": True,
            "heatmap_shape": heatmap.shape.as_list(),
            "max_activation": float(tf.math.reduce_max(heatmap)),
            "mean_activation": float(tf.math.reduce_mean(heatmap))
        }
        
    except Exception as e:
        logger.warning("Explanation generation failed", error=str(e))
        return {"error": f"Explanation failed: {str(e)}"}

@PREDICTION_LATENCY.time()
async def predict(self, image_data: bytes, explain: bool = False) -> Dict[str, Any]:
    """Main prediction function"""
    start_time = time.time()
    
    # Generate cache key
    cache_key = self._get_cache_key(image_data)
    
    # Check cache
    if self.config.enable_caching:
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            logger.info("Prediction served from cache", cache_key=cache_key[:8])
            return cached_result
    
    try:
        # Load and preprocess image
        image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            raise ValueError("Invalid image data")
        
        # Preprocess
        processed_image = self._preprocess_image(image)
        
        # Make prediction
        predictions = self.model.predict(
            np.expand_dims(processed_image, 0),
            verbose=0
        )
        
        # Process results
        probabilities = tf.nn.softmax(predictions[0]).numpy()
        predicted_class_idx = np.argmax(probabilities)
        predicted_class = self.class_names[predicted_class_idx]
        confidence = float(probabilities[predicted_class_idx])
        
        # Create result
        result = {
            "prediction": predicted_class,
            "confidence": confidence,
            "is_luxury": predicted_class == "luxury",
            "probabilities": {
                name: float(prob) 
                for name, prob in zip(self.class_names, probabilities)
            },
            "processing_time": time.time() - start_time,
            "model_version": self.config.model_version,
            "timestamp": datetime.now().isoformat()
        }
        
        # Add explanation if requested
        if explain:
            explanation = self._generate_explanation(processed_image)
            result["explanation"] = explanation
        
        # Update metrics
        PREDICTION_COUNTER.labels(
            model_version=self.config.model_version,
            class=predicted_class
        ).inc()
        
        # Cache result
        if self.config.enable_caching:
            self._save_to_cache(cache_key, result)
        
        logger.info(
            "Prediction completed",
            prediction=predicted_class,
            confidence=confidence,
            processing_time=result["processing_time"]
        )
        
        return result
        
    except Exception as e:
        ERROR_COUNTER.labels(error_type=type(e).__name__).inc()
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

async def predict_batch(self, images: List[bytes]) -> List[Dict[str, Any]]:
    """Batch prediction for multiple images"""
    results = []
    
    # Process images in parallel
    tasks = [self.predict(image_data) for image_data in images]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            processed_results.append({
                "error": str(result),
                "index": i
            })
        else:
            processed_results.append(result)
    
    return processed_results

def get_model_info(self) -> Dict[str, Any]:
    """Get model information"""
    if not self.model:
        return {"error": "Model not loaded"}
    
    return {
        "model_version": self.config.model_version,
        "input_shape": self.model.input_shape,
        "output_shape": self.model.output_shape,
        "total_params": self.model.count_params(),
        "class_names": self.class_names,
        "architecture": "EfficientNetV2B0",
        "last_updated": datetime.now().isoformat()
    }

def health_check(self) -> Dict[str, Any]:
    """Health check endpoint"""
    status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": self.config.model_version,
        "model_loaded": self.model is not None,
        "cache_available": self.cache is not None,
        "gpu_available": len(tf.config.list_physical_devices('GPU')) > 0
    }
    
    # Test model prediction
    try:
        dummy_input = np.random.random((1, *self.config.input_size, 3)).astype(np.float32)
        _ = self.model.predict(dummy_input, verbose=0)
        status["model_inference"] = "working"
    except Exception as e:
        status["model_inference"] = f"failed: {str(e)}"
        status["status"] = "unhealthy"
    
    return status
```

# Initialize service

config = ServiceConfig()
service = LuxuryCarService(config)

# FastAPI app

app = FastAPI(
title=“Luxury Car Classification Service”,
description=“Production-ready luxury car classification with cyberpunk aesthetics support”,
version=config.model_version,
docs_url=”/docs”,
redoc_url=”/redoc”
)

# Add CORS middleware

app.add_middleware(
CORSMiddleware,
allow_origins=[”*”],
allow_credentials=True,
allow_methods=[”*”],
allow_headers=[”*”],
)

@app.on_event(“startup”)
async def startup_event():
“”“Initialize service on startup”””
logger.info(“Luxury Car Classification Service starting up”, version=config.model_version)

```
# Initialize MLflow if enabled
if config.enable_mlflow:
    try:
        mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
        logger.info("MLflow initialized")
    except Exception as e:
        logger.warning("MLflow initialization failed", error=str(e))
```

@app.on_event(“shutdown”)
async def shutdown_event():
“”“Cleanup on shutdown”””
logger.info(“Service shutting down”)
if service.cache:
service.cache.close()

@app.get(”/”)
async def root():
“”“Root endpoint”””
return {
“service”: “Luxury Car Classification Service”,
“version”: config.model_version,
“status”: “operational”,
“docs”: “/docs”
}

@app.get(”/health”)
async def health():
“”“Health check endpoint”””
return service.health_check()

@app.get(”/info”)
async def model_info():
“”“Get model information”””
return service.get_model_info()

@app.get(”/metrics”)
async def metrics():
“”“Prometheus metrics endpoint”””
if not config.enable_metrics:
raise HTTPException(status_code=404, detail=“Metrics disabled”)

```
return generate_latest()
```

@app.post(”/predict”, response_model=PredictionResponse)
async def predict_single(
file: UploadFile = File(…),
explain: bool = False
):
“”“Predict luxury status of a single car image”””

```
# Validate file
if file.size > config.max_file_size:
    raise HTTPException(
        status_code=413,
        detail=f"File too large. Maximum size: {config.max_file_size} bytes"
    )

file_ext = Path(file.filename).suffix.lower()
if file_ext not in config.allowed_extensions:
    raise HTTPException(
        status_code=400,
        detail=f"Invalid file type. Allowed: {config.allowed_extensions}"
    )

# Read file
image_data = await file.read()

# Make prediction
result = await service.predict(image_data, explain=explain)

return PredictionResponse(**result)
```

@app.post(”/predict/batch”)
async def predict_batch(files: List[UploadFile] = File(…)):
“”“Predict luxury status for multiple car images”””

```
if len(files) > 10:  # Limit batch size
    raise HTTPException(
        status_code=400,
        detail="Maximum 10 files per batch"
    )

# Read all files
images_data = []
for file in files:
    if file.size > config.max_file_size:
        raise HTTPException(
            status_code=413,
            detail=f"File {file.filename} too large"
        )
    
    image_data = await file.read()
    images_data.append(image_data)

# Make batch prediction
results = await service.predict_batch(images_data)

return {"results": results, "count": len(results)}
```

@app.post(”/predict/url”)
async def predict_from_url(request: PredictionRequest):
“”“Predict from image URL”””
if not request.image_url:
raise HTTPException(status_code=400, detail=“Image URL required”)

```
try:
    # Download image
    import requests
    response = requests.get(request.image_url, timeout=10)
    response.raise_for_status()
    
    image_data = response.content
    
    # Make prediction
    result = await service.predict(image_data, request.explain)
    
    return PredictionResponse(**result)
    
except Exception as e:
    raise HTTPException(status_code=400, detail=f"Failed to process URL: {str(e)}")
```

@app.get(”/examples”)
async def get_examples():
“”“Get example predictions for demo”””
return {
“examples”: [
{
“description”: “Cyberpunk Luxury Mustang”,
“expected_prediction”: “luxury”,
“confidence_range”: “0.85-0.95”,
“features”: [“Neon lighting”, “Premium styling”, “Performance modifications”]
},
{
“description”: “Standard Family Car”,
“expected_prediction”: “standard”,
“confidence_range”: “0.75-0.90”,
“features”: [“Basic design”, “Standard wheels”, “No luxury indicators”]
}
],
“note”: “Upload your cyberpunk car images to see how they classify!”
}

# Production deployment script

def deploy_service():
“”“Deploy the service with production settings”””

```
# Configure for production
import multiprocessing

workers = min(config.workers, multiprocessing.cpu_count())

logger.info(
    "Starting production service",
    host=config.host,
    port=config.port,
    workers=workers
)

# Run with Uvicorn
uvicorn.run(
    "luxury_car_service:app",
    host=config.host,
    port=config.port,
    workers=workers,
    loop="uvloop",
    http="httptools",
    access_log=True,
    use_colors=True
)
```

# Docker configuration

dockerfile_content = ‘’’
FROM tensorflow/tensorflow:2.13.0-gpu

WORKDIR /app

# Install system dependencies

RUN apt-get update && apt-get install -y   
libglib2.0-0   
libsm6   
libxext6   
libxrender-dev   
libgomp1   
libglib2.0-0   
&& rm -rf /var/lib/apt/lists/*

# Install Python dependencies

COPY requirements.txt .
RUN pip install –no-cache-dir -r requirements.txt

# Copy application

COPY . .

# Expose port

EXPOSE 8000

# Health check

HEALTHCHECK –interval=30s –timeout=30s –start-period=60s –retries=3   
CMD curl -f http://localhost:8000/health || exit 1

# Run application

CMD [“python”, “luxury_car_service.py”]
‘’’

# Requirements.txt content

requirements_content = ‘’’
tensorflow>=2.13.0
fastapi>=0.100.0
uvicorn[standard]>=0.23.0
python-multipart>=0.0.6
pillow>=10.0.0
opencv-python>=4.8.0
numpy>=1.24.0
redis>=4.6.0
boto3>=1.28.0
mlflow>=2.5.0
prometheus-client>=0.17.0
structlog>=23.1.0
celery>=5.3.0
requests>=2.31.0
matplotlib>=3.7.0
seaborn>=0.12.0
‘’’

# Kubernetes deployment

## k8s_deployment = ‘’’
apiVersion: apps/v1
kind: Deployment
metadata:
name: luxury-car-service
labels:
app: luxury-car-service
spec:
replicas: 3
selector:
matchLabels:
app: luxury-car-service
template:
metadata:
labels:
app: luxury-car-service
spec:
containers:
- name: luxury-car-service
image: luxury-car-service:latest
ports:
- containerPort: 8000
env:
- name: REDIS_HOST
value: “redis-service”
- name: MLFLOW_TRACKING_URI
value: “http://mlflow-service:5000”
resources:
requests:
memory: “2Gi”
cpu: “1”
limits:
memory: “4Gi”
cpu: “2”
livenessProbe:
httpGet:
path: /health
port: 8000
initialDelaySeconds: 60
periodSeconds: 30
readinessProbe:
httpGet:
path: /health
port: 8000
initialDelaySeconds: 30
periodSeconds: 10

apiVersion: v1
kind: Service
metadata:
name: luxury-car-service
spec:
selector:
app: luxury-car-service
ports:

- port: 80
  targetPort: 8000
  type: LoadBalancer
  ‘’’

if **name** == “**main**”:
deploy_service()