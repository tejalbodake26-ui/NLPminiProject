import streamlit as st
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import torch

# Page Configuration
st.set_page_config(page_title="NLP Sentiment Comparison", page_icon="🧠", layout="wide")

# --- Load Models (Cached for performance) ---
@st.cache_resource
def load_vader():
    nltk.download('vader_lexicon', quiet=True)
    return SentimentIntensityAnalyzer()

@st.cache_resource
def load_roberta():
    model_name = "cardiffnlp/twitter-roberta-base-sentiment"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

with st.spinner("Loading NLP models (VADER & RoBERTa)... This may take a moment on first run."):
    sia = load_vader()
    tokenizer, model = load_roberta()

# --- Prediction Functions ---
def get_vader_scores(text):
    scores = sia.polarity_scores(text)
    if scores['compound'] >= 0.05:
        label = "Positive"
    elif scores['compound'] <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "Negative": round(scores['neg'], 4),
        "Neutral": round(scores['neu'], 4),
        "Positive": round(scores['pos'], 4),
        "Compound": round(scores['compound'], 4),
        "Label": label
    }

def get_roberta_scores(text):
    encoded_text = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        output = model(**encoded_text)
    scores = output[0][0].detach().numpy()
    scores = softmax(scores)
    
    scores_dict = {
        "Negative": round(float(scores[0]), 4),
        "Neutral": round(float(scores[1]), 4),
        "Positive": round(float(scores[2]), 4)
    }
    label = max(scores_dict, key=scores_dict.get)
    scores_dict["Label"] = label
    return scores_dict

# --- Streamlit UI ---
st.title("🧠 NLP Mini-Project: VADER vs. RoBERTa Sentiment Analysis")
st.markdown(
    "Compare a **Bag-of-Words / Lexicon model (VADER)** against a **Pretrained Transformer model (RoBERTa)** on any sentence."
)

examples = {
    "Custom Input": "",
    "Notebook Example (Oatmeal)": "This oatmeal is not good. Its mushy, soft, I don't like it. Quaker Oats is the way to go.",
    "Positive Example": "I am so happy! Great taffy at a great price.",
    "Sarcasm / Context Trick": "Oh great, another delay. Just what I needed today!",
    "Negation Trick": "I wouldn't say the movie was terrible, actually it was pretty decent."
}

selected_example = st.selectbox("Choose an example or select 'Custom Input':", list(examples.keys()))
user_input = st.text_area("Enter a sentence or review to analyze:", value=examples[selected_example], height=100)

if st.button("Analyze Sentiment", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a sentence first.")
    else:
        vader_res = get_vader_scores(user_input)
        roberta_res = get_roberta_scores(user_input)

        st.divider()
        st.subheader("📊 Model Predictions")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 1. VADER (Rule-Based)")
            st.info(f"**Overall Verdict:** {vader_res['Label']} (Compound: `{vader_res['Compound']}`)")
            st.metric("Positive", f"{vader_res['Positive']*100:.1f}%")
            st.metric("Neutral", f"{vader_res['Neutral']*100:.1f}%")
            st.metric("Negative", f"{vader_res['Negative']*100:.1f}%")

        with col2:
            st.markdown("### 2. RoBERTa (Transformer)")
            st.success(f"**Overall Verdict:** {roberta_res['Label']}")
            st.metric("Positive", f"{roberta_res['Positive']*100:.1f}%")
            st.metric("Neutral", f"{roberta_res['Neutral']*100:.1f}%")
            st.metric("Negative", f"{roberta_res['Negative']*100:.1f}%")

        st.divider()
        st.subheader("⚖️ Side-by-Side Score Comparison")

        comparison_df = pd.DataFrame({
            "Sentiment Class": ["Negative", "Neutral", "Positive"],
            "VADER Score": [vader_res["Negative"], vader_res["Neutral"], vader_res["Positive"]],
            "RoBERTa Score": [roberta_res["Negative"], roberta_res["Neutral"], roberta_res["Positive"]]
        })

        chart_col, table_col = st.columns([2, 1])

        with chart_col:
            st.bar_chart(comparison_df.set_index("Sentiment Class"))

        with table_col:
            st.dataframe(comparison_df, hide_index=True, use_container_width=True)
            if vader_res["Label"] == roberta_res["Label"]:
                st.write("✅ **Agreement:** Both models agree on the overall sentiment.")
            else:
                st.write("⚠️ **Disagreement:** The models interpreted the context differently!")
