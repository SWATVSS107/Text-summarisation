from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os
from contextlib import asynccontextmanager

MERGED_MODEL_PATH = os.path.join("models", "flan_t5_cnn_merged")
LORA_MODEL_PATH = os.path.join("models", "flan_t5_cnn")
BASE_MODEL_NAME = "google/flan-t5-large"

if os.path.exists(MERGED_MODEL_PATH):
    MODEL_PATH = MERGED_MODEL_PATH
    USE_MERGED = True
else:
    MODEL_PATH = LORA_MODEL_PATH
    USE_MERGED = False
    print("  Merged model not found. Using LoRA adapter (slower).")
    print("   Run: python src/merge_lora.py to create merged model")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

tokenizer = None
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model
    
    try:
        if USE_MERGED:
            print(" Loading merged model (fast mode)...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_PATH,
                torch_dtype=DTYPE
            )
        else:
            from peft import PeftModel
            print(" Loading tokenizer from base model...")
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
            
            print(" Loading base model...")
            base_model = AutoModelForSeq2SeqLM.from_pretrained(
                BASE_MODEL_NAME,
                torch_dtype=DTYPE
            )
            
            print(" Loading LoRA adapter...")
            model = PeftModel.from_pretrained(
                base_model,
                LORA_MODEL_PATH
            )
        
        model = model.to(DEVICE)
        model.eval()
        
        print(f" Model loaded successfully on {DEVICE}")
        if DEVICE == "cuda":
            print(" GPU:", torch.cuda.get_device_name(0))
    
    except Exception as e:
        print(f" Error loading model: {str(e)}")
        raise
    
    yield
    
    print(" Shutting down...")

app = FastAPI(
    title="FLAN-T5 CNN/DailyMail Summarization API",
    version="1.0",
    lifespan=lifespan
)

class SummarizeRequest(BaseModel):
    text: str
    max_length: int = 180
    min_length: int = 80
    length_penalty: float = 1.3
    num_beams: int = 4
    use_sampling: bool = False

@app.post("/summarize")
async def summarize(request: SummarizeRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        inputs = tokenizer(
            request.text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        generation_kwargs = {
            "max_length": request.max_length,
            "min_length": request.min_length,  
            "length_penalty": request.length_penalty, 
            "early_stopping": False,  
        }
        
        if request.use_sampling:
            generation_kwargs.update({
                "do_sample": True,
                "top_p": 0.9,
                "temperature": 0.7,
            })
        else:
            generation_kwargs.update({
                "num_beams": request.num_beams,
                "do_sample": False,
            })
        
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                **generation_kwargs
            )
        
        summary = tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True
        )
        
        return {
            "summary": summary,
            "device": DEVICE
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during summarization: {str(e)}")

@app.get("/")
async def root():
    return {
        "message": "FLAN-T5 CNN/DailyMail Summarization API",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "summarize": "/summarize (POST)"
        },
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "device": DEVICE
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "device": DEVICE
    }
