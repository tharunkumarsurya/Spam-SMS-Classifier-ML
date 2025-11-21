# Spam SMS Classifier — Project Report

## Title & Objective
**Spam SMS Classifier — Logistic Regression + TF-IDF**

Objective: Build a lightweight, explainable classifier to detect spam SMS messages using classical NLP features and a simple model.

## Tools / Frameworks
Python, pandas, scikit-learn, matplotlib, Streamlit.

## Approach / Workflow
1. Load SMSSpamCollection dataset (tab-separated).
2. Preprocess text (lowercase, remove URLs and punctuation).
3. TF-IDF vectorization (unigrams + bigrams).
4. Train Logistic Regression (liblinear) on stratified 80/20 split.
5. Evaluate on test set: accuracy, precision, recall, F1, ROC-AUC.
6. Save model and vectorizer; provide Streamlit demo for live predictions.

## Key Implementation Steps (short)
- Data loading and cleaning using pandas and regex preprocessing.
- Vectorizer: `TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.95)`.
- Model: `LogisticRegression(solver='liblinear', max_iter=1000)`.
- Metrics: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, ROC curve.
- Export model and vectorizer via `joblib` and serve in Streamlit app.

## Results / Observations (example)
- Dataset size (example): ~5,500 messages with ~13% spam.
- Example metrics (baseline): Accuracy ≈ 0.98, Precision ≈ 0.95, Recall ≈ 0.90, F1 ≈ 0.92, ROC-AUC ≈ 0.98.
- Confusion matrix shows few false positives/negatives; majority of errors are obfuscated spam.

## Learnings / Future Improvements
- TF-IDF + Logistic Regression is a strong baseline for this task: fast and interpretable.
- Improvements: hyperparameter tuning (GridSearchCV), CV, class imbalance handling, feature engineering (URLs/phone detection), or transformer-based embeddings for better generalization.
- Production concerns: continual retraining, adversarial spam, privacy and rate-limiting for model serving.

---
Report prepared for EONVERSE AI Intern Screening Challenge.
