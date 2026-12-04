from fastapi import FastAPI

app = FastAPI(title="Vouch")

@app.get("/health")
def health():
    return {"status": "ok"}
