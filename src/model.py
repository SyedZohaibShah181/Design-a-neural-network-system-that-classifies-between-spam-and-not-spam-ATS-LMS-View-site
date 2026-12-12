# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

import torch
import torch.nn as nn
from src.features import NUM_HAND_FEATURES

class SpamClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_hand=NUM_HAND_FEATURES):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc_hand = nn.Sequential(
            nn.Linear(num_hand, 32), nn.ReLU(), nn.Dropout(0.2))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 32, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, tokens, hand_feats):
        x = self.embedding(tokens)
        out, _ = self.lstm(x)
        scores = torch.softmax(self.attention(out).squeeze(-1), dim=1)
        text_vec = torch.bmm(scores.unsqueeze(1), out).squeeze(1)
        hand_vec = self.fc_hand(hand_feats)
        return self.classifier(torch.cat([text_vec, hand_vec], dim=1)).squeeze(-1)