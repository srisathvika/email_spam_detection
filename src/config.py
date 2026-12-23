"""Central configuration for the educational email security prototype."""
import os

DATASET_ID = "locuoco/the-biggest-spam-ham-phish-email-dataset-300000"
STREAM_LIMIT = 12000
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_FEATURES = 8000
N_ESTIMATORS = 180
LABEL_MAP = {0: "Legitimate", 1: "Phishing", 2: "Spam"}
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
