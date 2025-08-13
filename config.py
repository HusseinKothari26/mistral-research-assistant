import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# WORKS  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

# Model Configuration
LLM_MODEL = "mistralai/mistral-7b-instruct:free"  # Free Mistral model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence transformer model

# Vector Store Configuration
VECTOR_STORE_PATH = "./vector_store"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Memory Configuration
MEMORY_WINDOW = 3  # Keep last 3 conversations