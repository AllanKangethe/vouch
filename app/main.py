from fastapi import FastAPI
from psycopg.rows import dict_row
from pydantic import BaseModel
from app.db import get_connection
from app.retrieve import retrieve
from app.llm.generate import generate_answer, REFUSAL

DISCLAIMER = "*** Vouch is an AI and can make mistakes. It is a reading aid and not official guidance, it is not a legal advisor ***"
MAX_DISTANCE = 0.37

app = FastAPI(title="Vouch")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/sources")
def get_sources():
    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT d.file, d.name, d.version, d.url, d.retrieved, d.ingested_at,
                       count(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_file = d.file
                GROUP BY d.file
                ORDER BY d.file
            """)
            sources = cur.fetchall()
    return {"sources": sources}

class AskRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(request: AskRequest):
    question = request.question
    chunks = retrieve(question)
    best = chunks[0]["distance"] if chunks else None

    if best is None or best > MAX_DISTANCE:
        return {
            "answer" : REFUSAL,
            "sources" : [],
            "score" : best,
            "disclaimer" : DISCLAIMER
            }
    
    reply = generate_answer(question, chunks)
    if reply.strip() in REFUSAL:
        return {
                "answer" : REFUSAL,
                "sources" : [],
                "score" : best,
                "disclaimer" : DISCLAIMER
            }
    
    sources = []
    for c in chunks:
        sources.append({
            "file" : c["document_file"],
            "pdf_page" : c["pdf_page"],
            "printed_page" : c["printed_page"],
            "score" : c["distance"]})

    return {
        "answer" : reply,
        "score" : best, 
        "sources" : sources, 
        "disclaimer" : DISCLAIMER}