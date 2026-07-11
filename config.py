import os
import logging
from google import genai

# 配置全局日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# API Key 与模型配置
# 安全提示：如果提交作业，建议通过系统环境变量配置，避免硬编码 Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_ID = "gemini-2.5-flash"
EMBED_MODEL_ID = "gemini-embedding-001"