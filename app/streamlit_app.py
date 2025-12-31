import os
import time

import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_PATH = os.path.join("models", "flan_t5_cnn_merged")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

st.set_page_config(
    page_title="Text Summarizer",
    layout="wide",
)

st.title(" Text Summarization App")
st.caption("FLAN-T5 Large fine-tuned on CNN/DailyMail (Local, Private)")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
    ).to(DEVICE)
    model.eval()
    return tokenizer, model


if not os.path.exists(MODEL_PATH):
    st.error(
        f"Merged model not found at {MODEL_PATH}. "
        "Run `python src/merge_lora.py` first."
    )
    st.stop()

with st.spinner("Loading model... (first time may take ~1 min)"):
    tokenizer, model = load_model()

st.success(f"Model loaded on **{DEVICE.upper()}**")

text = st.text_area(
    "Enter text to summarize",
    height=300,
    placeholder="Paste news article, blog, or long text here...",
)

col1, col2, col3 = st.columns(3)

with col1:
    max_length = st.slider("Max length", 80, 300, 180)

with col2:
    min_length = st.slider("Min length", 30, 150, 80)

with col3:
    length_penalty = st.slider("Length penalty", 0.5, 2.0, 1.3, 0.1)

col4, col5 = st.columns(2)

with col4:
    num_beams = st.slider("Beam size", 2, 6, 4)

with col5:
    use_sampling = st.checkbox("Use sampling (more creative)", False)


if st.button("✨ Generate Summary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Summarizing..."):
            start_time = time.time()

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(DEVICE)

            generation_kwargs = {
                "max_length": max_length,
                "min_length": min_length,  
                "length_penalty": length_penalty,  
                "early_stopping": False, 
            }
            
            if use_sampling:
                generation_kwargs.update({
                    "do_sample": True,
                    "top_p": 0.9,
                    "temperature": 0.7,
                })
            else:
                generation_kwargs.update({
                    "num_beams": num_beams,
                    "do_sample": False,
                })
            
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    **generation_kwargs
                )

            summary = tokenizer.decode(
                output_ids[0],
                skip_special_tokens=True,
            )

            elapsed = time.time() - start_time

        st.subheader(" Summary")
        st.write(summary)

        st.caption(f" Generated in {elapsed:.2f} seconds")


st.markdown("---")

