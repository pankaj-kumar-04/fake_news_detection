import streamlit as st
import pickle
import re
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =======================
# 1. Load Trained Model
# =======================
with open("LogisticRegression.pkl", "rb") as f:
    model = pickle.load(f)

with open("TfidfVectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# --------------------------
# Text cleaning function
# --------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"http\S+|www\S+https\S+", "", text)
    text = re.sub(r"@\w+|\#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\n", "", text)
    text = re.sub(r"\d", "", text)
    return text

# --------------------------
# Prediction function
# --------------------------
def predict_news(news_text):
    news_text = clean_text(news_text)
    news_vec = vectorizer.transform([news_text])
    prediction = model.predict(news_vec)[0]
    return prediction

# --------------------------
# Streamlit UI
# --------------------------
st.title("📰 Fake News Detection App")
st.write("Paste a news article below and check if it's **True** or **Fake**.")

user_input = st.text_area("Enter News Text:")

if st.button("Check News"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text first.")
    else:
        result = predict_news(user_input)
        if result == "FAKE":
            st.error("❌ This looks like **Fake News**!")
        else:
            st.success("✅ This looks like **True News**!")
