# import pandas as pd
# import numpy as np
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, classification_report
# import joblib

# # Paths
# data_path = "data/spam.csv"
# model_dir = "model"
# model_path = os.path.join(model_dir, "model.pkl")
# vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")

# # Create model folder if not exists
# os.makedirs(model_dir, exist_ok=True)

# print("\n📥 Loading Dataset...")
# df = pd.read_csv(data_path, sep='\t', names=["label", "message"])

# # Encode labels
# print("📦 Preprocessing...")
# df['label_num'] = df['label'].map({"ham": 0, "spam": 1})

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(
#     df['message'], df['label_num'], test_size=0.2, random_state=42
# )

# # Vectorize text
# vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
# X_train_tfidf = vectorizer.fit_transform(X_train)
# X_test_tfidf = vectorizer.transform(X_test)

# # Train model
# print("🤖 Training Logistic Regression Model...")
# model = LogisticRegression()
# model.fit(X_train_tfidf, y_train)

# # Predict
# pred = model.predict(X_test_tfidf)

# # Metrics
# print("\n📊 Evaluation Results:")
# print("Accuracy:", accuracy_score(y_test, pred))
# print("\nClassification Report:\n", classification_report(y_test, pred))

# # Save model + vectorizer
# print("💾 Saving model and vectorizer...")
# joblib.dump(model, model_path)
# joblib.dump(vectorizer, vectorizer_path)

# print(f"\n✅ Training complete! Files saved:")
# print(f" - {model_path}")
# print(f" - {vectorizer_path}")



import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Paths
data_path = "data/spam.csv"
model_dir = "model"
model_path = os.path.join(model_dir, "model.pkl")
vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")

# Create model folder if not exists
os.makedirs(model_dir, exist_ok=True)

print("\n📥 Loading Dataset...")
# spam.csv is comma-separated and has extra columns
df = pd.read_csv(data_path, encoding="latin-1")

# Keep only the relevant columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Encode labels
print("📦 Preprocessing...")
df['label_num'] = df['label'].map({"ham": 0, "spam": 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42, stratify=df['label_num']
)

# Vectorize text
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
print("🤖 Training Logistic Regression Model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Predict
pred = model.predict(X_test_tfidf)

# Metrics
print("\n📊 Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))

# Save model + vectorizer
print("💾 Saving model and vectorizer...")
joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print(f"\n✅ Training complete! Files saved:")
print(f" - {model_path}")
print(f" - {vectorizer_path}")
