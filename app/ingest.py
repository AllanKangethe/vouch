import yaml
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from pgvector.psycopg import register_vector
import numpy as np
from app.db import get_connection
from app.llm.embeddings import get_embedder, DOCUMENT_PREFIX
import time

def process_documents(sources):

    pages = []
    # Loop through the documents in the sources.yaml file 
    for source in sources["documents"]:
        filepath = f"files/{source['file']}"
        
        print(f"\tProcessing {filepath} ...")
        reader = PdfReader(filepath)

        skipped = 0 # Skipped page counter
        # Loop through each page in the document and extract the text
        for index, page in enumerate(reader.pages):
           
            # Extract text
            text = page.extract_text()
            if len(text.strip()) < 50: # Skip pages < 50 characters
                print("WARNING: Skipping page {} of {} due to insufficient text length.".format(index + 1, source['file']))
                skipped += 1
                continue

            printed_page = (index + 1) - source['page_offset']
            # Create a Document object for each page with metadata
            page_doc = Document(
                page_content=text,
                metadata={
                    "source_file": source['file'],
                    "source_name": source['name'],
                    "version": source['version'],
                    "pdf_page": index + 1,
                    "printed_page": printed_page if printed_page > 0 else None
                },
            )
            
            pages.append(page_doc)
        print(f"\tCompleted processing {filepath}. Total pages processed: {len(reader.pages) - skipped}")

    return pages

# Chunk the text of pages into smaller pieces for embedding
def chunk_pages_text(pages):
    print(f"\tTotal pages to chunk: {len(pages)}")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    chunks = text_splitter.split_documents(pages)

    print(f"\tDivided into {len(chunks)} chunks")
    return chunks

def embedding(chunks):
    embedded_chunks = []

    # Create embeddings for the chunks using OllamaEmbeddings
    embedder = get_embedder()

    texts = [DOCUMENT_PREFIX + chunk.page_content for chunk in chunks]
    vectors = embedder.embed_documents(texts)

    for chunk, vector in zip(chunks, vectors):
        embedded_chunks.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": vector
        })

    print(f"\tEmbedded {len(embedded_chunks)} chunks, vector size {len(vectors[0])}")
    return embedded_chunks

def store(embedded_chunks, sources):

    # Create chunk table if it doesn't exist
    with get_connection() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn) 
        
        with conn.cursor() as cur:
            print("\tCreating documents table if it doesn't exist...")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                file text PRIMARY KEY NOT NULL,
                name text NOT NULL,
                version text NOT NULL,
                url text,
                retrieved date,
                ingested_at timestamptz NOT NULL DEFAULT now())
            """)
            
            print("\tCreating chunks table if it doesn't exist...")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id text PRIMARY KEY NOT NULL,
                document_file text NOT NULL REFERENCES documents(file),
                pdf_page int NOT NULL,
                printed_page int,
                start_index int NOT NULL,
                text text NOT NULL,
                embedding vector(768) NOT NULL)
            """)

            

        with conn.transaction():
            with conn.cursor() as cur:
                # Insert documents into the database
                for source in sources["documents"]:
                    cur.execute("""
                    INSERT INTO documents (
                    file, 
                    name,
                    version,
                    url,
                    retrieved
                    ) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (file) DO UPDATE SET
                    name = EXCLUDED.name,
                    version = EXCLUDED.version,
                    url = EXCLUDED.url,
                    retrieved = EXCLUDED.retrieved, 
                    ingested_at = now()
                    """,
                    (source['file'], 
                    source['name'],
                    source['version'],
                    source['url'],
                    source['retrieved']))

                    cur.execute(
                        "DELETE FROM chunks WHERE document_file = %s",
                        (source['file'],),
                        )
                    
                    


                    # Insert chunks into the database
                    for chunk in embedded_chunks:
                        metadata = chunk["metadata"]
                        if metadata['source_file'] != source['file']:
                            continue # Skip chunks that don't belong to the current document
                
                        # Create unique identifier for each chunk
                        identifier = (f"{metadata['source_file']}|" 
                        f"{metadata['version']}|"
                        f"{metadata['pdf_page']}|"
                        f"{metadata['start_index']}")
                
                        digest = hashlib.sha256(identifier.encode()).hexdigest()

                        # Insert the chunk into the database
                        cur.execute("""
                        INSERT INTO chunks (
                        id, 
                        document_file,
                        pdf_page,
                        printed_page,
                        start_index,
                        text,
                        embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (digest, 
                        metadata['source_file'],
                        metadata['pdf_page'],
                        metadata['printed_page'],
                        metadata['start_index'],
                        chunk['text'],
                        np.array(chunk['embedding']) ))
    print(f"\tStored {len(sources['documents'])} documents in the database.")
    print(f"\tStored {len(embedded_chunks)} chunks in the database.")
                    
if __name__ == "__main__":
    # Read the sources.yaml file 
    with open("files/sources.yaml", "r", encoding="utf-8") as f:
        sources = yaml.safe_load(f)

    print("\n******************* Ingest Starting *******************")
    start = time.perf_counter()
    print("\n\t-------------- Starting Document Processing -----------")
    pages = process_documents(sources)
    print("\n\t----------------- Starting Page Chunking --------------")
    chunks =chunk_pages_text(pages)
    print("\n\t------------------- Starting Embedding ----------------")
    embedded_chunks = embedding(chunks)
    print("\n\t------------------- Storing Embedding -----------------")
    store(embedded_chunks, sources)
    elapsed = time.perf_counter() - start
    print("\n****************** Ingest Completed *******************")
    print(f"\tTook {elapsed:.2f} seconds")

