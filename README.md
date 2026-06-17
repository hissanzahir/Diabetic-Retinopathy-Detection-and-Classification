---
title: Dr Detection Api
emoji: 🏆
colorFrom: purple
colorTo: gray
sdk: docker
pinned: false
---

# Diabetic-Retinopathy-Detection-and-Classification

FastAPI service for diabetic retinopathy detection and classification using EfficientNet-B4, with Grad-CAM explainability.

## Live demo

Hosted on Hugging Face Spaces: [hissanzahir/dr-detection-api](https://huggingface.co/spaces/hissanzahir/dr-detection-api)

## API

- `GET /health` — health check
- `POST /predict` — upload a fundus image (JPEG/PNG) for DR classification and heatmap

Check out the Hugging Face Spaces configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
