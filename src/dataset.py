# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.model_selection import train_test_split
from src.features import handcrafted

PAD, UNK = 0, 1

def build_vocab(texts, max_size=30000, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(str(t).split())
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, c in counter.most_common(max_size - 2):
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab

def encode(text, vocab, max_len=128):
    ids = [vocab.get(tok, UNK) for tok in str(text).split()][:max_len]
    ids += [PAD] * (max_len - len(ids))
    return ids

class SpamDataset(Dataset):
    def __init__(self, df, vocab, max_len=128):
        self.tokens = [encode(t, vocab, max_len) for t in df["clean"]]
        self.hands  = [handcrafted(raw) for raw in df["message"]]
        self.labels = df["y"].tolist()

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        return (torch.tensor(self.tokens[i], dtype=torch.long),
                torch.tensor(self.hands[i],  dtype=torch.float32),
                torch.tensor(self.labels[i], dtype=torch.float32))

def make_loaders(csv="data/processed/clean.csv", batch_size=64, max_len=128):
    df = pd.read_csv(csv).dropna(subset=["clean","message"])
    train_df, tmp_df = train_test_split(df, test_size=0.3, stratify=df["y"], random_state=42)
    val_df, test_df  = train_test_split(tmp_df, test_size=0.5, stratify=tmp_df["y"], random_state=42)

    vocab = build_vocab(train_df["clean"])
    return {
        "train": DataLoader(SpamDataset(train_df, vocab, max_len), batch_size=batch_size, shuffle=True),
        "val":   DataLoader(SpamDataset(val_df,   vocab, max_len), batch_size=batch_size),
        "test":  DataLoader(SpamDataset(test_df,  vocab, max_len), batch_size=batch_size),
    }, vocab