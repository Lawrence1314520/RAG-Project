import os
import pickle
from typing import Dict
from contextlib import asynccontextmanager
from fastapi import FastAPI
from config import logger

# 全局内存数据库和计数器
LOCAL_VECTOR_DB: Dict[str, Dict] = {}
DOC_ID_COUNTER = 1
DB_FILE = "local_vector_db.pkl"

def save_to_disk():
    """将内存向量库强制同步写入磁盘"""
    try:
        with open(DB_FILE, "wb") as f:
            pickle.dump({"db": LOCAL_VECTOR_DB, "counter": DOC_ID_COUNTER}, f)
        logger.info(f"【系统】知识库已成功同步到磁盘。当前总片段数: {len(LOCAL_VECTOR_DB)}")
    except Exception as e:
        logger.error(f"同步本地数据库文件失败: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """标准的 FastAPI 生命周期管理器：接管启动加载与安全关闭"""
    global LOCAL_VECTOR_DB, DOC_ID_COUNTER
    
    # 1. 【启动时】尝试从本地磁盘恢复向量数据
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "rb") as f:
                data = pickle.load(f)
                LOCAL_VECTOR_DB.update(data.get("db", {}))
                DOC_ID_COUNTER = data.get("counter", 1)
            logger.info(f"【系统】启动成功！从磁盘恢复了 {len(LOCAL_VECTOR_DB)} 个向量数据。")
        except Exception as e:
            logger.error(f"加载本地数据库文件失败: {e}")
            
    yield  # 框架运行分割线
    
    # 2. 【关闭时】安全将最终数据持久化
    logger.info("【系统】检测到服务正在关闭，正在安全备份向量数据...")
    save_to_disk()