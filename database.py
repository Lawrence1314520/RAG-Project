import os
import pickle
from typing import Dict
from contextlib import asynccontextmanager
from fastapi import FastAPI
from config import logger

LOCAL_VECTOR_DB: Dict[str, Dict] = {}
DOC_ID_COUNTER = 1
DB_FILE = "local_vector_db.pkl"

def save_to_disk():
    
    try:
        with open(DB_FILE, "wb") as f:
            pickle.dump({"db": LOCAL_VECTOR_DB, "counter": DOC_ID_COUNTER}, f)
        logger.info(f"【System】The knowledge base has been successfully synchronized to disk. Current total number of segments: {len(LOCAL_VECTOR_DB)}")
    except Exception as e:
        logger.error(f"Synchronizing local database file error: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    global LOCAL_VECTOR_DB, DOC_ID_COUNTER
    
    
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "rb") as f:
                data = pickle.load(f)
                LOCAL_VECTOR_DB.update(data.get("db", {}))
                DOC_ID_COUNTER = data.get("counter", 1)
            logger.info(f"【System】Startup successful. Recovered {len(LOCAL_VECTOR_DB)} vector data item from disk.")
        except Exception as e:
            logger.error(f"Fail to load local database file: {e}")
            
    yield
    
    
    logger.info("【System】Service shutdown detected, safely backing up vector data...")
    save_to_disk()