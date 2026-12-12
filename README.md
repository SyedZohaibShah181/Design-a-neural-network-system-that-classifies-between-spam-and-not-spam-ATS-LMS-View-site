# Roll number:PSEB-2026-010729  Name: Syed Zohaib Shah   Date:12/12/2026

# Spam Classifier Neural Network

A complete NLP pipeline to classify text messages as Spam or Ham (Not Spam).

## Architecture
- **Text Branch:** Embedding layer -> BiLSTM -> Attention Pooling
- **Feature Branch:** 10 handcrafted features (URL counts, uppercase ratios, keyword matches, etc.)
- **Classifier:** Feed-forward neural network fusing both branches.

## Results
- **Test Accuracy:** 98%
- **AUC:** 0.991
- **Chosen Threshold:** 0.58

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Preprocess data: `python -m src.preprocess`
3. Train model: `python -m src.train`
4. Evaluate model: `python -m src.evaluate`
5. Test prediction: `python -m src.predict`
6. Run API: `python -m uvicorn app.main:app --reload`