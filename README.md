# Smart SMS Scam Detection Using NLP

Three-class SMS classification: **Ham**, **Spam**, and **Smishing** (SMS phishing).
CS4083 Text Mining and Natural Language Processing · Effat University · Fall 2026

**Live app:** _paste the Streamlit link here_
**Model on Hugging Face:** _paste the Hugging Face link here_

## Project Overview

We compare three models on the same data split:

| Model | Type | Parameters |
|---|---|---:|
| TF-IDF + Linear SVM | Classical baseline | 10,672 features |
| BERT (bert-base-uncased) | Transformer | 109.5M |
| DistilBERT (distilbert-base-uncased) | Smaller Transformer | 67.0M |

## Dataset

- **SMS Phishing Dataset for Machine Learning and Pattern Recognition** (Mishra & Soni, 2022), Mendeley Data, DOI: 10.17632/f45bkkt8pr.1
- After cleaning: 5,797 messages (Ham 4,834 · Smishing 528 · Spam 435)
- Stratified split: 70% train · 15% validation · 15% test

## Results (test set, 870 messages)

| Metric | TF-IDF + SVM | BERT | DistilBERT |
|---|---:|---:|---:|
| Accuracy | 96.32% | 96.55% | 97.13% |
| Macro F1 | 88.18% | 88.10% | 90.57% |
| Weighted F1 | 96.07% | 96.36% | 97.01% |

- DistilBERT has the highest Macro F1, but the difference is not statistically significant (McNemar test, p > 0.05).
- Spam is the hardest class. Many errors come from unclear labels between Spam and Smishing.
- Many Smishing test messages are near-duplicates of training messages. Without them, Macro F1 is 0.840 / 0.842 / 0.882.

## Repository Structure

```
notebooks/        01_Dataset_Audit.ipynb, 02_Model_Experiments.ipynb
data/processed/   train.csv, validation.csv, test.csv
results/          metrics, reports, predictions
app/app.py        Streamlit app (uses the DistilBERT model from Hugging Face)
requirements.txt  libraries for the app
```

Trained models are not stored on GitHub because they are large. The DistilBERT model used by the app is on Hugging Face.

## Run the App Locally

```
pip install -r requirements.txt
streamlit run app/app.py
```

## Limitations

- English messages only, mostly older UK-style SMS.
- Labels come from the source of each message and some are unclear.
- App scores are softmax outputs, not guaranteed probabilities. A Ham result does not prove a message is safe.

## Credits

- Original code: https://github.com/HuiLing990511/SMS-Phishing-Detection (used with the author's permission), reorganized and extended.
- AI assistance was used with faculty approval and is acknowledged in the report.
