from pathlib import Path
import numpy as np
import tensorflow as tf
import os
from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import io

BASE_DIR = Path(__file__).parent
app = FastAPI(title="CIFAR-10 Classifier")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

model = None
version = "v1.0"
accuracy = 0.0

# CIFAR-10 class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

@app.on_event("startup")
def load_model():
    global model, accuracy
    print("Loading model...")
    model_path = os.path.join(BASE_DIR, "model_cifar.h5")
    model = tf.keras.models.load_model(model_path)
    
    
    accuracy = 0.8052 
    print(f"Model loaded. Version: {version}")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request, name="index.html", 
        context={
            "model_version": version, 
            "model_accuracy": f"{accuracy * 100:.2f}%",
            "dataset": "CIFAR-10"
        }
    )

@app.get("/health")
def health():
    return {"status": "healthy", "model_status": "loaded" if model else "not_loaded"}

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        # 1. Open as RGB and resize to 32x32 like training
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((32,32))
        img_array = np.array(img).astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0) # shape: (1, 32, 32, 3)
        
        pred = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(pred[0])
        confidence = float(np.max(pred[0]))
        
        return JSONResponse(content={
            "prediction": CLASS_NAMES[predicted_class_idx],
            "class_id": int(predicted_class_idx),
            "confidence": round(confidence, 4)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))