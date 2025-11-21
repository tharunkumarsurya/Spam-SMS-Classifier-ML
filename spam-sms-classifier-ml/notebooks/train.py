# import pandas as pd
# import re
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
# import joblib
# import os

# print('Loading data...')
# df = pd.read_csv('data/spam.csv', sep='\t', header=None, names=['label','message'])
# _df = df.copy()
# _df['label'] = _df['label'].map({'ham':0,'spam':1})

# def clean_text(s):
#     s = str(s).lower()
#     s = re.sub(r'http\\S+','',s)
#     s = re.sub(r'[^a-z0-9\\s]',' ',s)
#     s = re.sub(r'\\s+',' ',s).strip()
#     return s

# _df['clean'] = _df['message'].apply(clean_text)
# X = _df['clean']
# y = _df['label']
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# vectorizer = TfidfVectorizer(ngram_range=(1,2), max_df=0.95, min_df=1)
# X_train_tfidf = vectorizer.fit_transform(X_train)
# X_test_tfidf = vectorizer.transform(X_test)

# model = LogisticRegression(solver='liblinear', max_iter=1000)
# model.fit(X_train_tfidf, y_train)

# y_pred = model.predict(X_test_tfidf)
# y_proba = model.predict_proba(X_test_tfidf)[:,1]

# print('Accuracy:', accuracy_score(y_test, y_pred))
# print('Precision:', precision_score(y_test, y_pred))
# print('Recall:', recall_score(y_test, y_pred))
# print('F1:', f1_score(y_test, y_pred))
# print('ROC-AUC:', roc_auc_score(y_test, y_proba))

# os.makedirs('model', exist_ok=True)
# joblib.dump(model, 'model/model.pkl')
# joblib.dump(vectorizer, 'model/vectorizer.pkl')
# print('Saved model to model/model.pkl and vectorizer to model/vectorizer.pkl')



import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib
import os

print('Loading data...')
# Load spam.csv (comma-separated, with extra columns)
df = pd.read_csv('data/spam.csv', encoding='latin-1')

# Keep only the relevant columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Map labels: ham -> 0, spam -> 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Clean text
def clean_text(s):
    s = str(s).lower()
    s = re.sub(r'http\S+', '', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

df['clean'] = df['message'].apply(clean_text)

# Train/test split
X = df['clean']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_df=0.95, min_df=1)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Logistic Regression model
model = LogisticRegression(solver='liblinear', max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)
y_proba = model.predict_proba(X_test_tfidf)[:,1]

# Metrics
print('Accuracy:', accuracy_score(y_test, y_pred))
print('Precision:', precision_score(y_test, y_pred))
print('Recall:', recall_score(y_test, y_pred))
print('F1:', f1_score(y_test, y_pred))
print('ROC-AUC:', roc_auc_score(y_test, y_proba))

# Save model and vectorizer
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')
print('Saved model to model/model.pkl and vectorizer to model/vectorizer.pkl')