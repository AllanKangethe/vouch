import yaml
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import os
import hashlib
import psycopg
from pgvector.psycopg import register_vector
import numpy as np

def process_documents(sources):

    pages = []
    # Loop through the documents in the sources.yaml file 
    for source in sources["documents"]:
        filepath = f"files/{source['file']}"
        
        print(f"Processing {filepath} ...")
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
        print(f"Completed processing {filepath}. Total pages processed: {len(reader.pages) - skipped}")

    return pages

# Chunk the text of pages into smaller pieces for embedding
def chunk_pages_text(pages):
    print(f"Total pages to chunk: {len(pages)}")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    chunks = text_splitter.split_documents(pages)

    print(f"Divided into {len(chunks)} chunks")
    return chunks

def embedding(chunks):
    embedded_chunks = []

    # Create embeddings for the chunks using OllamaEmbeddings
    embedder = OllamaEmbeddings(
        model=os.environ["OLLAMA_EMBED_MODEL"],
        base_url=os.environ["OLLAMA_BASE_URL"]
    )

    DOC_PREFIX = "search_document: "
    texts = [DOC_PREFIX + chunk.page_content for chunk in chunks]
    vectors = embedder.embed_documents(texts)

    for chunk, vector in zip(chunks, vectors):
        embedded_chunks.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": vector
        })

    print(f"Embedded {len(embedded_chunks)} chunks, vector size {len(vectors[0])}")
    return embedded_chunks

def store(embedded_chunks, sources):
    # Create connection to PostgreSQL database
    conninfo = (
        f"host={os.environ['POSTGRES_HOST']} "
        f"port={os.environ['POSTGRES_PORT']} "
        f"dbname={os.environ['POSTGRES_DB']} "
        f"user={os.environ['POSTGRES_USER']} "
        f"password={os.environ['POSTGRES_PASSWORD']}"
    )

    # Create chunk table if it doesn't exist
    with psycopg.connect(conninfo) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn) 
        
        with conn.cursor() as cur:
            print("Creating documents table if it doesn't exist...")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                file text PRIMARY KEY NOT NULL,
                name text NOT NULL,
                version text NOT NULL,
                url text,
                retrieved date,
                ingested_at timestamptz NOT NULL DEFAULT now())
            """)
            
            print("Creating chunks table if it doesn't exist...")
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
    print(f"Stored {len(sources['documents'])} documents in the database.")
    print(f"Stored {len(embedded_chunks)} chunks in the database.")
                    
if __name__ == "__main__":
    # Read the sources.yaml file 
    with open("files/sources.yaml", "r", encoding="utf-8") as f:
        sources = yaml.safe_load(f)
    
    print("\n-------------- Starting Document Processing -----------")
    pages = process_documents(sources)
    print("\n----------------- Starting Page Chunking --------------")
    chunks =chunk_pages_text(pages)
    print("\n------------------- Starting Embedding ----------------")
    embedded_chunks = embedding(chunks)
    print("\n------------------- Storing Embedding -----------------")
    store(embedded_chunks, sources)
    print("\n------------------- Ingest Completed ------------------")