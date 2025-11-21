# SMS Spam Classifier (TF-IDF + Logistic Regression)

This repository contains a compact end-to-end ML experiment to classify SMS messages as **spam** or **ham**.
It includes training notebook, Streamlit demo app, and saved-model workflow.

## Contents
- `data/` - sample dataset (SMSSpamCollection, tab-separated)
- `notebooks/` - Jupyter notebook (training & evaluation)
- `app/` - Streamlit app to demo prediction
- `model/` - saved model and vectorizer (placeholders)
- `requirements.txt` - Python dependencies
- `REPORT.md` - 2-page project report

---
## Quick start (local)
1. Create and activate a Python environment (Python 3.9+ recommended).
2. Install requirements:
```
pip install -r requirements.txt
```
3. Train the model (run the notebook or run `notebooks/train.py` if you prefer a script).
4. Run the Streamlit demo:
```
streamlit run app/streamlit_app.py
```

## Notes
- The `data/` folder contains a small sample for quick tests. Replace with full `SMSSpamCollection` dataset for production training.
