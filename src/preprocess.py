# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

import re
from bs4 import BeautifulSoup

def clean_text(text: str) -> str:
    text = BeautifulSoup(text, "html.parser").get_text()
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " __URL__ ", text)
    text = re.sub(r"\S+@\S+", " __EMAIL__ ", text)
    text = re.sub(r"\d+", " __NUM__ ", text)
    text = re.sub(r"[^a-z_\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("data/raw/sms.tsv", sep="\t", header=None, names=["label","message"])
    df["clean"] = df["message"].astype(str).apply(clean_text)
    df["y"] = (df["label"] == "spam").astype(int)
    df.to_csv("data/processed/clean.csv", index=False)
    print("Saved to data/processed/clean.csv")
    print(df[["y","clean"]].head())