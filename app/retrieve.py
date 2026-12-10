from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
import numpy as np
from app.llm.embeddings import embed_query
from app.db import get_connection

def retrieve(question, k=5):
    vector = np.array(embed_query(question)) # Embed question

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT id, document_file, pdf_page, printed_page, text,
                embedding <=> %s AS distance
                FROM chunks
                ORDER BY distance
                LIMIT %s
            """, (vector, k))
            return cur.fetchall()       
    


