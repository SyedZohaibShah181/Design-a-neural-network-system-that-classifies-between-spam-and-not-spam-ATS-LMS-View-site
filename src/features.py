# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

import re
import numpy as np

URL_RE    = re.compile(r"http\S+|www\.\S+")
SHORT_RE  = re.compile(r"(bit\.ly|goo\.gl|tinyurl|t\.co)")
IP_URL_RE = re.compile(r"https?://\d{1,3}(\.\d{1,3}){3}")
MONEY_RE  = re.compile(r"\$|£|€|usd|dollar")
SPAM_KW   = ["free","winner","urgent","claim","prize","click",
             "guarantee","cash","offer","limited","act now","congratulations"]

def handcrafted(text: str) -> np.ndarray:
    t = str(text or "")
    tl = t.lower()
    return np.array([
        len(t),
        sum(c.isupper() for c in t) / max(len(t), 1),
        t.count("!") / max(len(t), 1),
        len(URL_RE.findall(t)),
        len(SHORT_RE.findall(t)),
        1 if IP_URL_RE.search(t) else 0,
        len(MONEY_RE.findall(tl)),
        sum(kw in tl for kw in SPAM_KW),
        len(re.findall(r"\d", t)) / max(len(t), 1),
        tl.count(" "),
    ], dtype=np.float32)

NUM_HAND_FEATURES = 10