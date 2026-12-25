import os
import tarfile
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

if not os.path.exists("./chroma_db") and os.path.exists("chroma_db.tar.gz"):
    with tarfile.open("chroma_db.tar.gz", "r:gz") as tar:
        tar.extractall(path=".")

app = FastAPI(title="IT Helpdesk RAG API")

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="it_helpdesk_tickets")

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class QueryRequest(BaseModel):
    question: str
    category: str | None = None
    top_k: int = 3

@app.post("/api/ask")
async def ask_helpdesk(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    query_embedding = embed_model.encode([req.question]).tolist()
    where_filter = {"category": req.category} if req.category and req.category != "ALL" else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=req.top_k,
        where=where_filter
    )

    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    context = "\n\n---\n\n".join(docs)
    system_prompt = (
        "Sen kurumsal bir IT Helpdesk asistanısın. Yalnızca aşağıda verilen geçmiş arıza kayıtlarına "
        "dayanarak Türkçe, net ve adım adım çözüm sun. Kayıtlarda çözüm yoksa tahmin yürütme ve "
        "'Bu arıza bilgi bankasında yer almıyor, L2 Sistem/Ağ ekibine yönlendirilmelidir.' de."
    )

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Bağlam Kayıtları:\n{context}\n\nKullanıcı Sorunu: {req.question}",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2
        )
    )

    sources = [
        {
            "subject": meta.get("subject", "Destek Kaydı"),
            "content": doc[:280] + "...",
            "category": meta.get("category", "Genel"),
            "priority": meta.get("priority", "medium"),
            "score": round(max(0, 1 - dist) * 100, 1)
        }
        for doc, meta, dist in zip(docs, metadatas, distances)
    ]

    return {
        "answer": response.text,
        "sources": sources
    }

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_ui():
    return FileResponse("static/index.html")
