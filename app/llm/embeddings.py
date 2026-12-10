import os
from langchain_ollama import OllamaEmbeddings

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

def get_embedder():
    return OllamaEmbeddings(
        model=os.environ["OLLAMA_EMBED_MODEL"],
        base_url=os.environ["OLLAMA_BASE_URL"],
    )

def embed_query(question):
    embedder = get_embedder()
    return embedder.embed_query(QUERY_PREFIX + question)


if __name__ == "__main__":
    print(len(embed_query("what is the time?")))