"""
FastAPI backend for the RAG demo.
"""

import asyncio
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_offline import RAGPipeline
import pdfplumber
from docx import Document
from io import BytesIO

import whisper
import tempfile

# Load Whisper model only once
whisper_model = whisper.load_model("base")

async def transcribe_video(file: UploadFile) -> str:
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result = whisper_model.transcribe(tmp_path)
    return result["text"]


async def extract_text(file: UploadFile) -> str:
    filename = file.filename.lower()
    await file.seek(0)

    if filename.endswith(".pdf"):
        with pdfplumber.open(file.file) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        return text

    elif filename.endswith(".docx"):
        contents = await file.read()
        doc = Document(BytesIO(contents))
        return "\n".join(p.text for p in doc.paragraphs)

    elif filename.endswith(".txt"):
        contents = await file.read()
        return contents.decode("utf-8")

    elif filename.endswith((".mp4", ".mp3", ".wav", ".m4a")):
        return await transcribe_video(file)

    else:
        raise HTTPException(status_code=400, detail="Unsupported file type")



class QueryRequest(BaseModel):
    question: str


# ✅ Instantiate app at the top-level so Docker/uvicorn can find it
static_dir = "/app/frontend/build"
app = FastAPI(title="RAG Demo API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = RAGPipeline()


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)) -> dict:
    contents: List[str] = []
    for file in files:
        try:
            contents.append(await extract_text(file))
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode file {file.filename}: {exc}")
    if contents:
        pipeline.ingest_documents(contents)
    return {"status": "success", "ingested": len(contents)}


@app.post("/query")
async def query(req: QueryRequest) -> dict:
    answer, sources = pipeline.query(req.question)
    return {"answer": answer, "sources": sources}


# Serve frontend if present
if static_dir and Path(static_dir).exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
