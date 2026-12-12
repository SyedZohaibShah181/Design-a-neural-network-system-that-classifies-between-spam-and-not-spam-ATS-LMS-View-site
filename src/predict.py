# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

import json, torch
from src.preprocess import clean_text
from src.features import handcrafted
from src.dataset import encode
from src.model import SpamClassifier

def load():
    ckpt = torch.load("models/best.pt", map_location="cpu", weights_only=False)
    model = SpamClassifier(vocab_size=len(ckpt["vocab"]))
    model.load_state_dict(ckpt["model"]); model.eval()
    thr = json.load(open("models/threshold.json"))["threshold"]
    return model, ckpt["vocab"], thr

def predict(text, model, vocab, thr):
    tok = torch.tensor([encode(clean_text(text), vocab)], dtype=torch.long)
    hand = torch.tensor([handcrafted(text)], dtype=torch.float32)
    with torch.no_grad():
        prob = torch.sigmoid(model(tok, hand)).item()
    return {"label": "spam" if prob > thr else "ham",
            "score": round(prob, 4), "threshold": thr}

if __name__ == "__main__":
    model, vocab, thr = load()
    for t in ["Congratulations! You won $1000. Click http://bit.ly/x to claim!",
              "Hey, are we still on for lunch tomorrow?"]:
        print(t, "->", predict(t, model, vocab, thr))