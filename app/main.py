# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src.predict import load, predict
import os

app = FastAPI(title="Spam Classifier")

# Load the model once when the server starts
MODEL, VOCAB, THR = load()

class Message(BaseModel):
    text: str

# Route to serve the HTML page
@app.get("/")
def read_root():
    # Get the absolute path to the index.html file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(base_dir, "index.html")
    return FileResponse(html_path)

@app.post("/predict")
def classify(message: Message):
    return predict(message.text, MODEL, VOCAB, THR)

@app.get("/health")
def health():
    return {"status": "ok"}