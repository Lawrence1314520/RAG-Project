from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from google.genai import types

from config import logger, client, MODEL_ID, EMBED_MODEL_ID
import database
import utils
import time

app = FastAPI(
    title="RAG System",
    description="Supports uploading docx, txt, pdf files",
    version="3.2.1",
    lifespan=database.lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequestHW2(BaseModel):
    prompt: str = Field(..., min_length=1, description="Question content cannot be empty")
    system_instruction: str = Field(
        default="You are a precise document analysis assistant." \
        "Please answer the question strictly based on the provided reference excerpts."\
        "If the information is unknown, please answer 'Not mentioned in the document'."\
        "Please provide your answer in plain text format; do not include any Markdown formatting syntax (such as **, ###, *, etc.)",
        description="system instructions"
    )
    doc_id: Optional[str] = Field(None)

    @field_validator('prompt')
    @classmethod
    def prompt_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Question content cannot be empty")
        return v

async def generate_gemini_stream_rag(system_instruction: str, user_prompt: str):
    final_prompt = user_prompt
    context_chunks = []

    if database.LOCAL_VECTOR_DB:
        try:
            logger.info("Vectorizing the user's questions")
            prompt_embed_resp = client.models.embed_content(
                model=EMBED_MODEL_ID,
                contents=user_prompt
            )
            prompt_vector = prompt_embed_resp.embeddings[0].values

            scored_docs = []
            for doc_id, doc_info in database.LOCAL_VECTOR_DB.items():
                similarity = utils.cosine_similarity(prompt_vector, doc_info["vector"])
                scored_docs.append((similarity, doc_info))

            scored_docs.sort(key=lambda x: x[0], reverse=True)
            top_k_docs = [doc for score, doc in scored_docs if score > 0.20][:2]

            if top_k_docs:
                for idx, doc in enumerate(top_k_docs):
                    context_chunks.append(f"【Reference segment {idx+1} comes from <{doc['doc_name']}>】:\n{doc['content']}")
                
                context_text = "\n\n".join(context_chunks)
                final_prompt = f"The content of reference document is as follows:\n{context_text}\n\nbased on the above reference of material, please answer user's question{user_prompt}"
                logger.info(f"Successfully retrieved and merged {len(top_k_docs)} pieces of context segment。")
            else:
                logger.warning("No semantically highly revelent segments were matched")

        except Exception as e:
            logger.error(f"Vector retrieval stream error. The reason of error: {str(e)}")
            yield "【System notification: Local vector retrieval error, switching to standard generation...】\n\n"

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.3
    )
    try:
        async for chunk in await client.aio.models.generate_content_stream(
            model=MODEL_ID,
            contents=final_prompt,
            config=config
        ):
            if chunk.text:
                yield chunk.text
    except Exception as e:
        logger.error(f"Unkonwn system error: {str(e)}")
        yield f"\n【System notification】Backend service error: {str(e)}"

@app.get("/api/health")
async def health_check_hw2():
    return {
        "status": "healthy",
        "version": "3.2.1 (Architectural Decoupling: Simplified Version)",
        "cached_docs_count": len(database.LOCAL_VECTOR_DB)
    }

@app.delete("/api/docs/delete/{target_name}", summary="Cascade delete the all vector fragments based on the raw document name")
async def delete_document_by_name(target_name: str): 
    global LOCAL_VECTOR_DB
    
    keys_to_delete = []
    for doc_id, info in list(database.LOCAL_VECTOR_DB.items()):
        
        if target_name in info["doc_name"]:
            keys_to_delete.append(doc_id)
            
    if not keys_to_delete:
        raise HTTPException(status_code=404, detail=f"Cannot find the vector related with【{target_name}】")
      
    for key in keys_to_delete:
        del database.LOCAL_VECTOR_DB[key]
    
    database.save_to_disk()
    
    logger.info(f"【System】Cascade delete the document【{target_name}】successfully and {len(keys_to_delete)} pieces of vector segment related to it")
    return {
        "message": f"delete document【{target_name}】successfully, cascade delete {len(keys_to_delete)} pieces of relevant vector segments"
    }

@app.post("/api/docs/add", summary="Adding, loading documents and constructing vector index")
async def add_document_fragment(
    content: Optional[str] = Form(None, description="Manually entered text content"),
    doc_name: Optional[str] = Form(None, description="Manually entered text name"),
    file: Optional[UploadFile] = File(None, description="Uploaded PDF/Word/TXT document")
):
    final_content = ""
    final_name = ""

    try:
        if file:
            final_name = file.filename
            file_bytes = await file.read()
            final_content = utils.parse_file_to_text(file_bytes, final_name)
        elif content:
            final_name = doc_name or "Untitled plain text snippet"
            final_content = content.strip()
        else:
            raise HTTPException(status_code=400, detail="No valid text content or uploaded files detected")

        if len(final_content) < 10:
            raise HTTPException(status_code=400, detail="document content too short, the parsed text must be at least 10 characters long")

        chunks = utils.split_text_into_chunks(final_content, chunk_size=600, chunk_overlap=100)
        logger.info(f"Generating the cloud-based vector embeddings for text : {final_name}, divided into {len(chunks)} pieces of segments")
        
        for i, chunk in enumerate(chunks):
            embed_resp = client.models.embed_content(
                model=EMBED_MODEL_ID,
                contents=chunk
            )
            vector = embed_resp.embeddings[0].values

            doc_id = f"doc_{database.DOC_ID_COUNTER}"
            database.LOCAL_VECTOR_DB[doc_id] = {
                "content": chunk,
                "doc_name": f"{final_name} (segment {i+1})",
                "vector": vector,
                "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            database.DOC_ID_COUNTER += 1
            
            logger.info(f"Successfully generating vector for segment ID: {doc_id}")

            time.sleep(0.6) 
        
        database.save_to_disk()

        return {
            "message": f"document【{final_name}】parsing complete, divided into {len(chunks)} pieces of segments and generatin vector"
        }

    except Exception as e:
        logger.error(f"Generating vector error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal processing error: {str(e)}")

@app.get("/api/docs/list")
async def list_documents():
    return {
        "total_count": len(database.LOCAL_VECTOR_DB),
        "documents": [
            {
                "doc_id": doc_id,
                "doc_name": info["doc_name"],
                "create_time": info["create_time"],
                "content_preview": info["content"][:50] + "..." if len(info["content"]) > 50 else info["content"]
            }
            for doc_id, info in database.LOCAL_VECTOR_DB.items()
        ]
    }

@app.post("/api/chat/stream")
async def chat_stream_hw2(request: ChatRequestHW2):
    return StreamingResponse(
        generate_gemini_stream_rag(request.system_instruction, request.prompt),
        media_type="text/plain"
    )

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)