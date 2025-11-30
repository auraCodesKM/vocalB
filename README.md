# VocalWell.ai AI Voice Analysis Backend

Deployed on Hugging Face Spaces.

## Quick Deploy to Hugging Face

1. Create account at https://huggingface.co
2. Create new Space (SDK: Docker)
3. Clone this repo and push:

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/vocalwell-backend
cd vocalwell-backend
cp -r /path/to/your/back/* .
git add .
git commit -m "Deploy backend"
git push
```

## API Endpoint

```
POST /analyze
```

## Local Development

```bash
python app.py
```

Server runs on http://localhost:7860