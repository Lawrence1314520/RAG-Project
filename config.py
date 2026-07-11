import os
import logging
from google import genai
from dotenv import load_dotenv  # Uncomment if using a `.env` file

# Load environment variables from a .env file if present
load_dotenv()

# Configure global logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Defensive Check: Ensure the variable exists before initializing the client
if not os.getenv("GEMINI_API_KEY"):
    logger.error("GEMINI_API_KEY environment variable not found.")
    raise ValueError("Missing GEMINI_API_KEY environment variable.")

# Initialize the client
# The SDK automatically picks up the GEMINI_API_KEY environment variable.
client = genai.Client()

MODEL_ID = "gemini-2.5-flash"
EMBED_MODEL_ID = "gemini-embedding-001"

logger.info("Gemini client successfully initialized.")