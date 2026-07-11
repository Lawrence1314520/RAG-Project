import io
import math
from typing import List
from pypdf import PdfReader
from docx import Document as DocxDocument

def split_text_into_chunks(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> List[str]:
    """简单的固定步长切片机制"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """计算两个向量的余弦相似度"""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_product = sum(x * y for x, y in zip(v1, v2))
    norm_a = math.sqrt(sum(x * x for x in v1))
    norm_b = math.sqrt(sum(y * y for y in v2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def parse_file_to_text(file_bytes: bytes, filename: str) -> str:
    """将上传的 PDF/Word/TXT 二进制文件解析为纯文本"""
    ext = filename.split(".")[-1].lower()
    text = ""
    
    if ext == "txt":
        text = file_bytes.decode("utf-8", errors="ignore")
    elif ext == "pdf":
        pdf_file = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    elif ext in ["docx", "doc"]:
        docx_file = io.BytesIO(file_bytes)
        doc = DocxDocument(docx_file)
        text = "\n".join([p.text for p in doc.paragraphs])
    else:
        raise ValueError(f"不支持的文件类型: {ext}")
        
    return text.strip()