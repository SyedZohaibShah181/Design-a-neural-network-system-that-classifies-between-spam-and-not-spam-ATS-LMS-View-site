
# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026
import torch, numpy as np, json
from sklearn.metrics import (f1_score, roc_auc_score, classification_report)
from src.dataset import make_loaders
from src.model import SpamClassifier

def load_model(path="models/best.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SpamClassifier(vocab_size=len(ckpt["vocab"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["vocab"]

@torch.no_grad()
def get_probs(model, loader):
    probs, labels = [], []
    for tok, hand, y in loader:
        probs.extend(torch.sigmoid(model(tok, hand)).numpy())
        labels.extend(y.numpy())
    return np.array(probs), np.array(labels)

def best_threshold(probs, labels):
    best = (0, 0.5)
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(labels, (probs > t).astype(int), zero_division=0)
        if f1 > best[0]: best = (f1, t)
    return best[1]

def main():
    loaders, _ = make_loaders()
    model, _ = load_model()

    val_p, val_y = get_probs(model, loaders["val"])
    thr = best_threshold(val_p, val_y)
    print(f"Chosen threshold: {thr:.2f}")

    test_p, test_y = get_probs(model, loaders["test"])
    preds = (test_p > thr).astype(int)
    print(classification_report(test_y, preds, target_names=["ham","spam"]))
    print("AUC:", roc_auc_score(test_y, test_p))
    json.dump({"threshold": thr}, open("models/threshold.json","w"))

if __name__ == "__main__":
    main()