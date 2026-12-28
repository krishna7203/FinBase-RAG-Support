"""FastAPI transport for the RAG service."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from rag import answer_question, get_retriever, config

ROOT=Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(app):
    get_retriever()  # Build vector index at boot; fail early on missing data.
    config()
    yield

app=FastAPI(title="FinBase RAG Support API", version="1.0.0", description="Assessment-only financial policy assistant. No transactions or personal financial advice.", lifespan=lifespan)

class Question(BaseModel):
    question: str = Field(min_length=2,max_length=600,examples=["What is the foreclosure charge if I close my personal loan in 18 months?"])
    previous_question: str = Field(default="",max_length=600)
    @field_validator("question")
    @classmethod
    def non_blank(cls,value):
        value=value.strip()
        if len(value)<2: raise ValueError("Question cannot be blank")
        return value

@app.get("/api/health")
def health():
    r=get_retriever()
    provider,model=config()
    return {"status":"ok","provider":provider,"model":model,"documents":len(r.documents),"chunks":len(r.chunks),
            "provider_configured": provider!="gemini" or bool(os.getenv("GEMINI_API_KEY"))}

@app.get("/api/documents")
def documents():
    return get_retriever().documents

@app.get("/api/evaluation")
def evaluation():
    path=ROOT/"evaluation"/"results.json"
    if not path.exists(): raise HTTPException(404,"Generate results using python evaluate.py")
    return json.loads(path.read_text(encoding="utf-8"))

@app.post("/api/ask")
def ask(payload:Question):
    return answer_question(payload.question,payload.previous_question)

@app.get("/api/source/{filename}")
def document(filename:str):
    allowed={x["file"] for x in get_retriever().documents}
    if filename not in allowed: raise HTTPException(404,"Source not found")
    return FileResponse(ROOT/"data"/filename,media_type="application/pdf",headers={"Content-Disposition":f'inline; filename="{filename}"'})

@app.get("/",include_in_schema=False)
def index():
    return FileResponse(ROOT/"static"/"index.html")

app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
