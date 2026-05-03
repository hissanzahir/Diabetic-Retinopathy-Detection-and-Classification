# main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from predict import predict, MODEL
from gradcam import GradCAM

app = FastAPI(title="DR Detection API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

gradcam = GradCAM(MODEL)

@app.get("/health")
def health():
    return {"status": "ok", "model": "EfficientNet-B4"}

@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(400, "Only JPEG/PNG images accepted")
    image_bytes = await file.read()
    result      = predict(image_bytes)
    heatmap_b64 = gradcam.generate(
        result.pop("tensor"), result["class_id"], image_bytes
    )
    return {
        "class_id"  : result["class_id"],
        "class_name": result["class_name"],
        "confidence": result["confidence"],
        "heatmap"   : heatmap_b64
    }
