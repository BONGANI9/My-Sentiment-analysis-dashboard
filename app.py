# app.py
import streamlit as st
import pandas as pd
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------
# 1. Load models
# ----------------------------
@st.cache_resource
def load_models():
    # Hugging Face
    hf_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    # Vader
    vader = SentimentIntensityAnalyzer()
    return hf_model, vader

hf_model, vader = load_models()

# ----------------------------
# 2. Helper functions
# ----------------------------
def analyze_huggingface(text):
    """
    Analyze sentiment using Hugging Face model.
    The DistilBERT model only outputs POSITIVE/NEGATIVE, so we use confidence scores
    to determine neutral cases.
    """
    if not text or text.strip() == "":
        return "NEUTRAL"
    
    result = hf_model(text)[0]
    score = result['score']
    label = result['label'].upper()
    
    # If confidence is low (close to 0.5), consider it neutral
    # Since the model is binary, we use a threshold approach
    if score < 0.7:  # Low confidence threshold
        return "NEUTRAL"
    
    return label

def analyze_vader(text):
    """
    Analyze sentiment using Vader.
    """
    if not text or text.strip() == "":
        return "NEUTRAL"
        
    scores = vader.polarity_scores(text)
    compound = scores["compound"]
    
    if compound >= 0.05:
        return "POSITIVE"
    elif compound <= -0.05:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

def calculate_accuracy(df, model_col, truth_col="GroundTruth"):
    """
    Calculate accuracy comparing model predictions to ground truth.
    """
    # Filter out empty ground truth values
    valid_mask = (df[truth_col].notna()) & (df[truth_col].str.strip() != "")
    
    if not valid_mask.any():
        return 0.0
    
    valid_df = df[valid_mask]
    
    # Compare predictions (case insensitive)
    correct = (valid_df[model_col].str.upper() == valid_df[truth_col].str.upper()).sum()
    total = len(valid_df)
    
    return round(correct / total * 100, 2) if total > 0 else 0.0

def plot_accuracy_comparison(acc_hf, acc_vader):
    """
    Create a bar chart comparing accuracies.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = ["Hugging Face", "Vader"]
    accuracies = [acc_hf, acc_vader]
    colors = ["#6fa8dc", "#f6b26b"]
    
    bars = ax.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc}%', ha='center', va='bottom', fontweight='bold')
    
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    return fig

# ----------------------------
# 3. Streamlit UI
# ----------------------------
st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")

st.title("📊 Sentiment Analysis Dashboard")
st.write("Compare Hugging Face and Vader sentiment predictions.")

# ----------------------------
# Single text analysis
# ----------------------------
st.header("🔍 Single Text Analysis")

col1, col2 = st.columns([3, 1])
with col1:
    user_text = st.text_area("Enter text for sentiment analysis:", 
                            "I love this bootcamp, it's amazing!",
                            height=100)
with col2:
    st.write("**Test Examples:**")
    if st.button("😊 Positive", key="pos"):
        user_text = "I love this! It's absolutely amazing!"
    if st.button("😐 Neutral", key="neu"):
        user_text = "This is okay, I guess."
    if st.button("😞 Negative", key="neg"):
        user_text = "I hate this, it's terrible!"

if st.button("🔍 Analyze Single Text", type="primary"):
    if user_text.strip():
        with st.spinner("Analyzing..."):
            hf_result = analyze_huggingface(user_text)
            vader_result = analyze_vader(user_text)
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**Hugging Face:** {hf_result}")
        with col2:
            st.success(f"**Vader:** {vader_result}")
    else:
        st.warning("Please enter some text to analyze.")

# ----------------------------
# CSV upload for batch testing
# ----------------------------
st.header("📂 Batch Testing with CSV")

# Instructions
with st.expander("📝 CSV Format Instructions"):
    st.write("""
    **Required columns:**
    - `text`: The text to analyze
    
    **Optional columns:**
    - `GroundTruth`: Manual labels (POSITIVE, NEGATIVE, NEUTRAL)
    
    **Example CSV:**
    ```
    text,GroundTruth
    "I love this!",POSITIVE
    "This is okay",NEUTRAL
    "I hate it",NEGATIVE
    ```
    """)

uploaded_file = st.file_uploader("Upload CSV with a 'text' column", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        
        if "text" not in df.columns:
            st.error("❌ CSV must contain a 'text' column.")
        else:
            st.success("✅ File uploaded successfully!")
            st.write(f"**Data preview** ({len(df)} rows):")
            st.dataframe(df.head(), use_container_width=True)

            # Add GroundTruth column if it doesn't exist
            if "GroundTruth" not in df.columns:
                df["GroundTruth"] = ""
                st.info("📝 Added empty 'GroundTruth' column for manual labeling.")

            # Apply sentiment analysis
            with st.spinner("Running sentiment analysis..."):
                df["HuggingFace"] = df["text"].apply(analyze_huggingface)
                df["Vader"] = df["text"].apply(analyze_vader)

            st.success("🎉 Sentiment analysis complete!")

            # Show results
            st.subheader("📊 Analysis Results")
            result_cols = st.columns(3)
            
            # Count sentiments for each model
            hf_counts = df["HuggingFace"].value_counts()
            vader_counts = df["Vader"].value_counts()
            
            with result_cols[0]:
                st.write("**Hugging Face Results:**")
                for sentiment in ["POSITIVE", "NEUTRAL", "NEGATIVE"]:
                    count = hf_counts.get(sentiment, 0)
                    st.write(f"{sentiment}: {count}")
            
            with result_cols[1]:
                st.write("**Vader Results:**")
                for sentiment in ["POSITIVE", "NEUTRAL", "NEGATIVE"]:
                    count = vader_counts.get(sentiment, 0)
                    st.write(f"{sentiment}: {count}")

            # Manual ground truth editing
            st.subheader("✏️ Label Ground Truth (Optional)")
            st.write("Edit the 'GroundTruth' column to add manual labels for accuracy calculation:")
            
            # Store dataframe in session state to persist edits
            if 'edited_df' not in st.session_state:
                st.session_state.edited_df = df.copy()
            
            # Update session state dataframe with current analysis results
            st.session_state.edited_df["HuggingFace"] = df["HuggingFace"]
            st.session_state.edited_df["Vader"] = df["Vader"]
            
            # Use session state dataframe for editing
            edited_df = st.data_editor(
                st.session_state.edited_df, 
                num_rows="dynamic", 
                use_container_width=True,
                key="data_editor",
                column_config={
                    "GroundTruth": st.column_config.SelectboxColumn(
                        "GroundTruth",
                        help="Select the correct sentiment",
                        width="medium",
                        options=["", "POSITIVE", "NEUTRAL", "NEGATIVE"],
                    ),
                    "text": st.column_config.TextColumn(
                        "Text",
                        width="large",
                        max_chars=200,
                    )
                }
            )
            
            # Update session state with edits
            st.session_state.edited_df = edited_df

            # Accuracy calculation
            col1, col2 = st.columns([1, 3])
            with col1:
                calc_accuracy = st.button("📈 Calculate Accuracy", type="primary")
            with col2:
                # Show current label count
                current_labels = (st.session_state.edited_df["GroundTruth"].notna() & 
                                (st.session_state.edited_df["GroundTruth"].str.strip() != "")).sum()
                st.write(f"**Current labels:** {current_labels}/{len(st.session_state.edited_df)}")
            
            if calc_accuracy:
                # Use the session state dataframe for accuracy calculation
                labeled_count = (st.session_state.edited_df["GroundTruth"].notna() & 
                               (st.session_state.edited_df["GroundTruth"].str.strip() != "")).sum()
                
                if labeled_count == 0:
                    st.warning("⚠️ No ground truth labels found. Please add some labels in the 'GroundTruth' column above.")
                    st.info("💡 **Tip:** Click on the dropdown in the GroundTruth column and select POSITIVE, NEUTRAL, or NEGATIVE for each row you want to evaluate.")
                else:
                    acc_hf = calculate_accuracy(st.session_state.edited_df, "HuggingFace")
                    acc_vader = calculate_accuracy(st.session_state.edited_df, "Vader")

                    st.subheader("📊 Accuracy Results")
                    st.write(f"**Based on {labeled_count} labeled samples**")
                    
                    # Display results in columns
                    acc_col1, acc_col2 = st.columns(2)
                    with acc_col1:
                        st.metric("Hugging Face Accuracy", f"{acc_hf}%")
                    with acc_col2:
                        st.metric("Vader Accuracy", f"{acc_vader}%")

                    # Bar chart
                    if acc_hf > 0 or acc_vader > 0:
                        fig = plot_accuracy_comparison(acc_hf, acc_vader)
                        st.pyplot(fig)
                        plt.close(fig)  # Close to free memory
                    
                    # Detailed breakdown
                    with st.expander("📋 Detailed Accuracy Breakdown"):
                        valid_mask = (st.session_state.edited_df["GroundTruth"].notna()) & (st.session_state.edited_df["GroundTruth"].str.strip() != "")
                        valid_df = st.session_state.edited_df[valid_mask]
                        
                        st.write("**Hugging Face Predictions vs Ground Truth:**")
                        hf_comparison = pd.crosstab(valid_df["GroundTruth"], valid_df["HuggingFace"], margins=True)
                        st.dataframe(hf_comparison)
                        
                        st.write("**Vader Predictions vs Ground Truth:**")
                        vader_comparison = pd.crosstab(valid_df["GroundTruth"], valid_df["Vader"], margins=True)
                        st.dataframe(vader_comparison)

            # Download results
            st.subheader("📥 Download Results")
            csv_data = st.session_state.edited_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="💾 Download Results CSV",
                data=csv_data,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )
            
            # Add a reset button to clear session state if needed
            if st.button("🔄 Reset Data (Upload New File)", type="secondary"):
                if 'edited_df' in st.session_state:
                    del st.session_state.edited_df
                st.rerun()

    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.write("Please make sure your CSV file is properly formatted.")