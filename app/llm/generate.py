import os
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model=os.environ["OLLAMA_CHAT_MODEL"],
    base_url=os.environ["OLLAMA_BASE_URL"],
    reasoning=False,          # thinking off
    temperature=0,
)

if __name__ == "__main__":
    reply = llm.invoke("my name is allan")
    print(reply.content)