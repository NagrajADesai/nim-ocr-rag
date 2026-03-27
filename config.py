"""
Central Configuration File
Holds all settings, model names, and API secrets for the project.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==========================================
# API and Server Configuration
# ==========================================
API_HOST = "0.0.0.0"
API_PORT = 8000
API_URL = f"http://localhost:{API_PORT}"
API_TITLE = "OCR and RAG API"

# ==========================================
# Qdrant Database Configuration
# ==========================================
QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION_NAME = "ocr_documents"
QDRANT_SEARCH_LIMIT = 3

# ==========================================
# Document Processing Configuration
# ==========================================
# Chunking settings for breaking down text before inserting into the vector DB
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# DPI for rendering PDF pages to images
PDF_RENDER_DPI = 100

# Image optimization settings
MAX_IMAGE_B64_LEN = 180000

# ==========================================
# NVIDIA API Secrets & Configuration
# ==========================================
OCR_API_KEY = os.getenv("OCR_MODEL", "")
EMBEDDING_API_KEY = os.getenv("EMBEDDING", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")

# API Endpoints
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OCR_INVOKE_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v1"

# Model Names
EMBEDDING_MODEL_NAME = "nvidia/llama-3.2-nemoretriever-300m-embed-v1"
CHAT_MODEL_NAME = "meta/llama-3.1-8b-instruct"

# Generation settings
CHAT_TEMPERATURE = 0.2
CHAT_MAX_TOKENS = 1024
