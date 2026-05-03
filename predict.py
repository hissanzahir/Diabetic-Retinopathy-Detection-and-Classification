# predict.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image, ImageFilter
import numpy as np
import io

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH  = "/app/efficientnet_b4_best.pth"   # inside Docker container
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── MODEL DEFINITION ─────────────────────────────────────────────────────────
# Matches build_efficientnet_b4() exactly from step4_train_efficientnet.ipynb
def build_model():
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features  # 1792
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 5)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

MODEL = build_model()

# ── PREPROCESSING ────────────────────────────────────────────────────────────
# Paper-exact pipeline (Shamrat et al. 2024):
#   Median filter (3x3) → Gamma correction (γ=1.5) → Resize 380x380
# NOTE: 380x380 is EfficientNet-B4 native input — matches val_transform in training
def preprocess(image_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.filter(ImageFilter.MedianFilter(size=3))
    img_np  = np.array(img, dtype=np.float32) / 255.0
    img_np  = np.power(img_np, 1.0 / 1.5) * 255.0
    img     = Image.fromarray(img_np.astype(np.uint8))
    transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0).to(DEVICE)

# ── INFERENCE ────────────────────────────────────────────────────────────────
def predict(image_bytes: bytes) -> dict:
    tensor = preprocess(image_bytes)
    with torch.no_grad():
        logits = MODEL(tensor)
        probs  = F.softmax(logits, dim=1)
    class_id   = int(probs.argmax())
    confidence = float(probs[0][class_id]) * 100
    return {
        "class_id"  : class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": round(confidence, 2),
        "tensor"    : tensor   # passed to gradcam, popped before JSON response
    }
