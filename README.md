# Text Summarizer Project

Fine-tuned FLAN-T5 Large model for text summarization using LoRA on CNN/DailyMail dataset.

## Project Structure

```
text_summarizer/
├── app/
│   ├── main.py              # FastAPI server (run with uvicorn)
│   └── streamlit_app.py     # Streamlit UI (run with streamlit)
├── src/
│   ├── config.py            # Configuration settings
│   ├── merge_lora.py        # Merge LoRA adapter into base model
│   ├── train_lora.py        # Train LoRA adapter
│   ├── train.py             # Full model training
│   ├── inference.py         # Inference helper
│   └── test_model.py        # Test model script
├── models/                  # Trained models (not in GitHub - too large)
│   ├── flan_t5_cnn/         # LoRA adapter (training output)
│   └── flan_t5_cnn_merged/  # Merged model (production ready)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

**Note:** Model files are excluded from GitHub (too large). Train models locally using the scripts in `src/`.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Visit: http://localhost:8000/docs

### 3. Run Streamlit UI
```bash
streamlit run app/streamlit_app.py
```
Visit: http://localhost:8501

## Files Explained

- **app/main.py** - FastAPI REST API for summarization
- **app/streamlit_app.py** - Interactive web UI
- **src/merge_lora.py** - One-time script to merge LoRA weights
- **src/train_lora.py** - Script to train LoRA adapter
- **models/** - Contains trained models (keep both folders)

## Notes

- Models are already trained and ready to use
- Use `flan_t5_cnn_merged` for production (faster)
- Use `flan_t5_cnn` if you want to retrain or modify

