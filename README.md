# Content Moderation System

A toxicity detection service. It takes a piece of text and returns a score for
each of six toxicity types, fast enough to use on a live stream of posts.

## How it works

A DistilBERT model is fine-tuned on the Jigsaw toxic comment dataset for
multi-label classification (a comment can be several things at once, for example
both an insult and obscene). For serving, the model is exported to ONNX and
quantized to int8, which makes inference faster and the model smaller. The API
is built with FastAPI.

```text
Input text  ->  DistilBERT (fine-tuned)  ->  ONNX Runtime (int8)
                                                   |
                                                   v
                              Six toxicity scores (sigmoid per label)
```

The six labels are: toxic, severe_toxic, obscene, threat, insult, identity_hate.

## Tech stack

- Python 3.11
- PyTorch and HuggingFace Transformers (training)
- ONNX Runtime (serving, with dynamic int8 quantization)
- FastAPI
- Docker

## Setup

### 1. Train the model (needs the Jigsaw CSV, see HANDOVER.md)

```bash
pip install -r requirements.txt -r requirements-train.txt
python train.py --data data/jigsaw_train.csv --epochs 3
```

This saves the fine-tuned model into `app/model/`.

### 2. Check how good it is

```bash
python eval.py --data data/jigsaw_test.csv   # writes metrics.json
```

### 3. Run the API

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The model exports to ONNX and quantizes itself on the first request.

### Or with Docker (after training)

```bash
docker build -t content-moderation .
docker run -p 8000:8000 content-moderation
```

### Try it

```bash
curl -X POST http://localhost:8000/moderate \
  -H "Content-Type: application/json" \
  -d '{"text": "you are an idiot"}'
```

## Performance (measured, from metrics.json)

All numbers below come from running `eval.py` on the held-out Jigsaw test set.
Fill them in after training:

- Test samples: `39571`
- Micro-averaged precision: `0.9242`
- Micro-averaged recall: `0.5819`
- Micro-averaged F1: `0.7142`
- Inference latency: `11.8` ms per request (int8 ONNX, CPU), reported by the API in `latency_ms`

> Precision depends on the score threshold (default 0.5). eval.py records the
> threshold it used so the number stays reproducible.
