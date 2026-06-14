from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .model import ToxicityClassifier

app = FastAPI(
    title="Content Moderation API",
    description="Toxicity detection with a fine-tuned DistilBERT model served via ONNX",
)

# Load the model once when the server starts.
classifier = ToxicityClassifier()


class ModerationRequest(BaseModel):
    text: str


class ModerationResponse(BaseModel):
    toxic: float
    severe_toxic: float
    obscene: float
    threat: float
    insult: float
    identity_hate: float
    latency_ms: float = 0.0


@app.get("/")
def read_root():
    return {"message": "Content Moderation API is active"}


@app.post("/moderate", response_model=ModerationResponse)
def moderate_text(request: ModerationRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text is required")
    try:
        return classifier.predict(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
