from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from google.genai import types

# 引入自定义的子模块
from config import logger, client, MODEL_ID, EMBED_MODEL_ID
import database
import utils
import time

# 初始化应用并挂载规范的生命周期机制
app = FastAPI(
    title="智能文档助手 - 本地原生 RAG 增强版",
    description="支持本地余弦相似度、PDF/Word/TXT文件解析上传",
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
    prompt: str = Field(..., min_length=1, description="用户提问，不能为空")
    system_instruction: str = Field(
        default="You are a precise document analysis assistant." \
        "Please answer the question strictly based on the provided reference excerpts."\
        "If the information is unknown, please answer 'Not mentioned in the document'."\
        "Please provide your answer in plain text format; do not include any Markdown formatting syntax (such as **, ###, *, etc.)",
        description="系统指令"
    )
    doc_id: Optional[str] = Field(None)

    @field_validator('prompt')
    @classmethod
    def prompt_not_empty(cls, v):
        if not v.strip():
            raise ValueError("提问内容不能为空")
        return v

async def generate_gemini_stream_rag(system_instruction: str, user_prompt: str):
    final_prompt = user_prompt
    context_chunks = []

    if database.LOCAL_VECTOR_DB:
        try:
            logger.info("【RAG】正在将用户的提问进行向量化...")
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
                    context_chunks.append(f"【参考片段 {idx+1} 来自 <{doc['doc_name']}>】:\n{doc['content']}")
                
                context_text = "\n\n".join(context_chunks)
                final_prompt = f"参考文档内容如下：\n{context_text}\n\n根据上述参考内容，请回答用户问题：{user_prompt}"
                logger.info(f"【RAG】成功自动检索并合并了 {len(top_k_docs)} 条相关上下文片段。")
            else:
                logger.warning("【RAG】未匹配到语义高度相关的片段。")

        except Exception as e:
            logger.error(f"【RAG】向量检索流出错。错误原因: {str(e)}")
            yield "【系统提示：本地向量检索异常，正在转为常规生成...】\n\n"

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
        logger.error(f"未知系统错误: {str(e)}")
        yield f"\n【系统提示】后端服务异常: {str(e)}"

# ==========================================
# 路由接口定义
# ==========================================
@app.get("/api/health")
async def health_check_hw2():
    return {
        "status": "healthy",
        "version": "3.2.1 (架构解耦精简版)",
        "cached_docs_count": len(database.LOCAL_VECTOR_DB)
    }

@app.delete("/api/docs/delete/{target_name}", summary="根据原始文档名称级联删除其所有向量片段")
async def delete_document_by_name(target_name: str):
    global LOCAL_VECTOR_DB
    
    # 找出所有包含 target_name 或者是其片段的 key
    keys_to_delete = []
    for doc_id, info in list(database.LOCAL_VECTOR_DB.items()):
        # 只要片段的 doc_name 包含了你要删除的原始文件名，就加入删除队列
        if target_name in info["doc_name"]:
            keys_to_delete.append(doc_id)
            
    if not keys_to_delete:
        raise HTTPException(status_code=404, detail=f"未找到与【{target_name}】相关的向量数据")
        
    # 执行级联删除
    for key in keys_to_delete:
        del database.LOCAL_VECTOR_DB[key]
        
    # 关键：删除后立即同步更新到本地 pkl 文件，防止重启后复活
    database.save_to_disk()
    
    logger.info(f"【系统】已成功级联删除文档【{target_name}】及其相关的 {len(keys_to_delete)} 个向量片段")
    return {
        "message": f"成功卸载文档【{target_name}】，级联清理了 {len(keys_to_delete)} 个关联向量片段！"
    }

@app.post("/api/docs/add", summary="添加文档/上传文件并构建向量索引")
async def add_document_fragment(
    content: Optional[str] = Form(None, description="手动输入的文本内容"),
    doc_name: Optional[str] = Form(None, description="手动输入的文档名称"),
    file: Optional[UploadFile] = File(None, description="上传的 PDF/Word/TXT 文件")
):
    final_content = ""
    final_name = ""

    try:
        if file:
            final_name = file.filename
            file_bytes = await file.read()
            final_content = utils.parse_file_to_text(file_bytes, final_name)
        elif content:
            final_name = doc_name or "未命名纯文本片段"
            final_content = content.strip()
        else:
            raise HTTPException(status_code=400, detail="未检测到有效的文本内容或上传文件")

        if len(final_content) < 10:
            raise HTTPException(status_code=400, detail="文档内容过短，解析出的文本至少需要 10 个字符")

        chunks = utils.split_text_into_chunks(final_content, chunk_size=600, chunk_overlap=100)
        logger.info(f"正在为文本生成云端向量编码: {final_name}，共切分为 {len(chunks)} 个片段")
        
        # === 找到这行开始替换 ===
        for i, chunk in enumerate(chunks):
            embed_resp = client.models.embed_content(
                model=EMBED_MODEL_ID,
                contents=chunk
            )
            vector = embed_resp.embeddings[0].values

            doc_id = f"doc_{database.DOC_ID_COUNTER}"
            database.LOCAL_VECTOR_DB[doc_id] = {
                "content": chunk,
                "doc_name": f"{final_name} (片段 {i+1})",
                "vector": vector,
                "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            database.DOC_ID_COUNTER += 1
            
            logger.info(f"成功为片段建立向量。ID: {doc_id}")

            # 新增这一行：每次调用完谷歌接口，让程序原地睡 0.6 秒
            # 平摊并发请求，彻底解决 429 RESOURCE_EXHAUSTED 报错
            time.sleep(0.6) 
        # === 替换到这里结束 ===

        # 文件组处理完立即触发存盘
        database.save_to_disk()

        return {
            "message": f"文档【{final_name}】解析完成，成功切分为 {len(chunks)} 个片段并构建向量索引！"
        }

    except Exception as e:
        logger.error(f"构建向量时发生错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"内部处理错误: {str(e)}")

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
    # 注意这里因为改了文件名，启动要指向 "main:app"
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)