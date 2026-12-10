from fastapi import FastAPI
from psycopg.rows import dict_row

from app.db import get_connection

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