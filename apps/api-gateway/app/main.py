from fastapi import FastAPI

app = FastAPI(title="Screenshot-to-Figma API Gateway", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
