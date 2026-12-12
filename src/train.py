# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

import torch, torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from src.dataset import make_loaders
from src.model import SpamClassifier

def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for tok, hand, y in loader:
            tok, hand = tok.to(device), hand.to(device)
            probs.extend(torch.sigmoid(model(tok, hand)).cpu().numpy())
            labels.extend(y.numpy())
    return probs, labels

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders, vocab = make_loaders()
    model = SpamClassifier(vocab_size=len(vocab)).to(device)

    # Calculate class imbalance weights
    n_pos = sum(y.sum().item() for _,_,y in loaders["train"])
    n_neg = len(loaders["train"].dataset) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1, patience, bad = 0, 3, 0
    for epoch in range(15):
        model.train()
        total_loss = 0
        for tok, hand, y in loaders["train"]:
            tok, hand, y = tok.to(device), hand.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(tok, hand), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        probs, labels = evaluate(model, loaders["val"], device)
        preds = [1 if p > 0.5 else 0 for p in probs]
        f1 = f1_score(labels, preds, zero_division=0)
        p  = precision_score(labels, preds, zero_division=0)
        r  = recall_score(labels, preds, zero_division=0)
        
        print(f"Epoch {epoch+1}: loss={total_loss/len(loaders['train']):.4f} "
              f"val F1={f1:.4f} P={p:.4f} R={r:.4f}")

        if f1 > best_f1:
            best_f1, bad = f1, 0
            torch.save({"model": model.state_dict(), "vocab": vocab}, "models/best.pt")
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

if __name__ == "__main__":
    main()