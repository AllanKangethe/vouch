import yaml
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import os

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

def store(embedded_chunks):
    pass # Finish storing in db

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
    store(embedded_chunks)