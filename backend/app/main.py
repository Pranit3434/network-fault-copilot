from fastapi import FastAPI

app = FastAPI(title="Network Fault Copilot")

@app.get("/helth")
def health():
    return {"status": "ok"}