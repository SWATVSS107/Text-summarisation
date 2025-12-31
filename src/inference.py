from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

base_model = "google/flan-t5-large"
lora_path = "models/flan_t5_cnn_lora"

tokenizer = AutoTokenizer.from_pretrained(lora_path)

model = AutoModelForSeq2SeqLM.from_pretrained(base_model)
model = PeftModel.from_pretrained(model, lora_path)
model.to(device)
model.eval()

def summarize(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    outputs = model.generate(
        **inputs,
        max_length=150,
        num_beams=4
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
