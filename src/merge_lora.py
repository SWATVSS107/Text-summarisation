import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel
import os
import sys

# Fix encoding for Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE_MODEL = "google/flan-t5-large"
LORA_PATH = os.path.join("models", "flan_t5_cnn")
OUTPUT_PATH = os.path.join("models", "flan_t5_cnn_merged")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("[*] Loading base model...")
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    dtype=dtype
)

print("[*] Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)

print("[*] Merging LoRA into base model...")
model = model.merge_and_unload()

print("[*] Saving merged model...")
model.save_pretrained(OUTPUT_PATH)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(OUTPUT_PATH)

print("[+] LoRA merged successfully!")
print(f"[+] Saved at: {OUTPUT_PATH}")

