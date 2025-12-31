import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = os.path.join("models", "flan_t5_cnn_merged")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"Using device: {DEVICE}")

# -----------------------------
# LOAD MODEL & TOKENIZER
# -----------------------------
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=DTYPE
).to(DEVICE)

model.eval()
print("Model loaded successfully!")

# -----------------------------
# SUMMARIZATION FUNCTION
# -----------------------------
def summarize(text, max_length=100, num_beams=6):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(DEVICE)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# -----------------------------
# INTERACTIVE TEST
# -----------------------------
if __name__ == "__main__":
    print("\n=== TEXT SUMMARIZATION TEST ===")
    print("Paste your text below (press ENTER twice to summarize):\n")

    user_input = []
    while True:
        line = input()
        if line.strip() == "":
            break
        user_input.append(line)

    text = " ".join(user_input)

    if not text.strip():
        print("No input provided.")
    else:
        print("\nSummarizing...\n")
        summary = summarize(text)

        print("----- SUMMARY -----")
        print(summary)
        print("-------------------")
