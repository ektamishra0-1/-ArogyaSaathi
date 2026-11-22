# ArogyaSaathi Backend

FastAPI backend for the ArogyaSaathi multilingual public healthcare navigation prototype.

## Requirements
- Python 3.11

## Install
```bash
pip install .
```

## Run locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API
- Health: `/api/v1/health`
- Chat: `/api/v1/chat`
- API documentation: `/docs`

The production document index requires the verified source PDFs, document manifest, and processed JSONL files under `data/`.
