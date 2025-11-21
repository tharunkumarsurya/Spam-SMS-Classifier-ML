# import streamlit as st
# import joblib
# import os
# import re

# st.set_page_config(page_title='SMS Spam Classifier')
# st.title('SMS Spam Classifier')

# MODEL_PATH = os.path.join('..','model','model.pkl') if os.path.exists(os.path.join('..','model','model.pkl')) else os.path.join('model','model.pkl')
# VEC_PATH = os.path.join('..','model','vectorizer.pkl') if os.path.exists(os.path.join('..','model','vectorizer.pkl')) else os.path.join('model','vectorizer.pkl')

# # Try to load model & vectorizer; if missing, show instructions
# model = None
# vectorizer = None
# try:
#     model = joblib.load(MODEL_PATH)
#     vectorizer = joblib.load(VEC_PATH)
# except Exception as e:
#     st.warning('Model or vectorizer not found. Run the training notebook to generate model/model.pkl and model/vectorizer.pkl.')

# text = st.text_area('Enter SMS text here', height=150)
# if st.button('Predict'):
#     if not text.strip():
#         st.warning('Please enter some text.')
#     else:
#         clean = text.lower()
#         clean = re.sub(r'http\\S+','',clean)
#         clean = re.sub(r'[^a-z0-9\\s]',' ',clean)
#         clean = re.sub(r'\\s+',' ',clean).strip()
#         if model is None or vectorizer is None:
#             st.error('Model not available. See README to train the model.')
#         else:
#             X = vectorizer.transform([clean])
#             proba = model.predict_proba(X)[0][1]
#             label = model.predict(X)[0]
#             st.write('**Prediction:**', 'SPAM' if label==1 else 'HAM')
#             st.write('**Spam probability:**', f"{proba:.3f}")
#             if proba > 0.5:
#                 st.warning('Likely spam. Be careful with links or requests for personal info.')
#             else:
#                 st.success('Likely ham (not spam).')


import streamlit as st
import joblib
import os
import re
import pandas as pd

st.set_page_config(page_title='SMS Spam Classifier')
st.title('SMS Spam Classifier')

# Load model and vectorizer
MODEL_PATH = os.path.join('..','model','model.pkl') if os.path.exists(os.path.join('..','model','model.pkl')) else os.path.join('model','model.pkl')
VEC_PATH = os.path.join('..','model','vectorizer.pkl') if os.path.exists(os.path.join('..','model','vectorizer.pkl')) else os.path.join('model','vectorizer.pkl')

model = None
vectorizer = None
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
except Exception as e:
    st.warning('Model or vectorizer not found. Run the training notebook to generate model/model.pkl and model/vectorizer.pkl.')

# Initialize message list in session state
if 'messages' not in st.session_state:
    st.session_state['messages'] = []

st.subheader("1️⃣ Type a message manually")
new_message = st.text_area('Enter SMS text here', height=100)

if st.button('Add Message'):
    if not new_message.strip():
        st.warning('Please enter some text to add.')
    else:
        st.session_state['messages'].append(new_message.strip())
        st.success('Message added!')

# CSV uploader
st.subheader("2️⃣ Or choose messages from a CSV file")
uploaded_file = st.file_uploader("Upload spam.csv or any CSV with messages", type=['csv'])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding="latin-1")

        # Handle spam.csv structure (v1 = label, v2 = message)
        if 'message' in df.columns:
            msg_col = 'message'
        elif 'v2' in df.columns:
            msg_col = 'v2'
        else:
            st.error("CSV must have a column named 'message' or 'v2'.")
            msg_col = None

        if msg_col:
            selected_messages = st.multiselect(
                "Select messages to add from CSV",
                options=df[msg_col].dropna().tolist()
            )
            if st.button('Add Selected CSV Messages'):
                st.session_state['messages'].extend(selected_messages)
                st.success(f"{len(selected_messages)} messages added from CSV!")
    except Exception as e:
        st.error(f"Error reading CSV: {e}")

# Display current messages
if st.session_state['messages']:
    st.subheader('Messages to Detect')
    for idx, msg in enumerate(st.session_state['messages']):
        st.write(f"{idx+1}. {msg}")

# Detect all messages
if st.button('Detect All Messages'):
    if not st.session_state['messages']:
        st.warning('No messages to detect. Add messages first.')
    elif model is None or vectorizer is None:
        st.error('Model not available. See README to train the model.')
    else:
        st.subheader('Detection Results')
        for idx, msg in enumerate(st.session_state['messages']):
            clean = str(msg).lower()
            clean = re.sub(r'http\S+','',clean)
            clean = re.sub(r'[^a-z0-9\s]',' ',clean)
            clean = re.sub(r'\s+',' ',clean).strip()
            X = vectorizer.transform([clean])
            proba = model.predict_proba(X)[0][1]
            label = model.predict(X)[0]
            st.write(f"**Message {idx+1}:** {msg}")
            st.write('**Prediction:**', 'SPAM' if label==1 else 'HAM')
            st.write('**Spam probability:**', f"{proba:.3f}")
            if proba > 0.5:
                st.warning('Likely spam.')
            else:
                st.success('Likely ham.')

# Optional: clear all messages
if st.button('Clear All Messages'):
    st.session_state['messages'] = []
    st.success('All messages cleared!')