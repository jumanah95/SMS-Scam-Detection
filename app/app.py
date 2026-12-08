
import streamlit as st
import torch
import pandas as pd

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SMS Scam Detection",
    page_icon="📩",
    layout="centered"
)

MODEL_PATH = (
    "/content/drive/MyDrive/SMS_Scam_Detection/"
    "03_Trained_Models/distilbert/best_checkpoint"
)

MAX_LENGTH = 128

LABELS = {
    0: "Ham",
    1: "Smishing",
    2: "Spam"
}

LABEL_DESCRIPTIONS = {
    "Ham": "Legitimate message",
    "Smishing": "Potential SMS phishing message",
    "Spam": "Unwanted or unsolicited message"
}

# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        MODEL_PATH
    )

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# --------------------------------------------------
# 3. Application interface
# --------------------------------------------------

st.title("📩 SMS Scam Detection")

st.write(
    "Enter an SMS message to classify it as "
    "Ham, Smishing, or Spam."
)

st.divider()

with st.sidebar:
    st.header("About the Categories")

    st.markdown(
        """
        **Ham**

        Legitimate SMS messages.

        **Smishing**

        SMS messages that may attempt to steal
        personal or financial information.

        **Spam**

        Unwanted or unsolicited messages.
        """
    )

    st.divider()

    st.caption(
        "Powered by a fine-tuned DistilBERT model."
    )


# --------------------------------------------------
# 4. SMS input
# --------------------------------------------------

message = st.text_area(
    "Enter your SMS message",
    placeholder="Type or paste your SMS message here...",
    height=160
)

analyze_button = st.button(
    "Analyze Message",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 5. Classification
# --------------------------------------------------

if analyze_button:

    if not message.strip():

        st.warning("Please enter an SMS message first.")

    else:

        try:

            with st.spinner("Analyzing your message..."):

                tokenizer, model, device = load_model()

                inputs = tokenizer(
                    message,
                    truncation=True,
                    padding="max_length",
                    max_length=MAX_LENGTH,
                    return_attention_mask=True,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                with torch.inference_mode():

                    outputs = model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=1
                    )[0]

                predicted_id = int(
                    torch.argmax(probabilities).item()
                )

                predicted_label = LABELS[predicted_id]

                prediction_scores = {
                    LABELS[i]: round(
                        float(probabilities[i].item()) * 100, 2
                    )
                    for i in range(len(LABELS))
                }

            # --------------------------------------------------
            # 6. Display results
            # --------------------------------------------------

            st.divider()

            st.subheader("Classification Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Category",
                    predicted_label
                )

            with col2:
                st.metric(
                    "Model Score",
                    f"{prediction_scores[predicted_label]:.2f}%"
                )

            st.info(
                LABEL_DESCRIPTIONS[predicted_label]
            )

            st.subheader("Prediction Scores")

            scores_df = pd.DataFrame({
                "Category": list(prediction_scores.keys()),
                "Score (%)": list(prediction_scores.values())
            }).set_index("Category")

            st.bar_chart(scores_df)

            st.caption(
                "Scores represent the model's softmax outputs. "
                "They are not guaranteed probabilities or proof "
                "that a message is safe."
            )

        except Exception as error:

            st.error(
                f"An error occurred during classification: {error}"
            )


# --------------------------------------------------
# 7. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "SMS Scam Detection | Deep Learning and NLP Project"
)
