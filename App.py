from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

import io
import httpx
import pathlib
import uvicorn
import numpy as np


# ── App Setup ──
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]) # Allow all origins


# ── Load Model Weights ──
def Load_Model_Weights(file_path):
    data = np.load(file_path)
    weights, biases = [], []
    i = 0
    while f"w_{i}" in data:
        weights.append(data[f"w_{i}"])
        biases.append(data[f"b_{i}"])
        i += 1
    return weights, biases


# ── Process Image (Convert to 28x28 grayscale, MNIST format) ──
def Process_Image(Img_Bytes):
    Img = Image.open(io.BytesIO(Img_Bytes)).convert("L") # Convert to grayscale
    Img = np.array(Img).astype("float32") # Convert PIL Image to numpy array

    # Normalizing 0-1 (Jpg, Jpeg contains Values till 0-255)
    if Img.max() > 2: Img = Img / 255

    # Resize to 28x28 if needed
    if Img.shape[0] != 28 or Img.shape[1] != 28:
        img_pil = Image.fromarray((Img * 255).astype(np.uint8))
        img_resized = img_pil.resize((28, 28), Image.Resampling.NEAREST)
        Img = np.array(img_resized).astype('float32') / 255

    # PNG: Replace transparent pixels with white
    if len(Img.shape) == 3 and Img.shape[2] == 4:
        alpha = Img[:, :, 3]
        Img = Img[:, :, :3] * alpha[:, :, None] + (1 - alpha[:, :, None])

    # Convert RGB to grayscale (Luminance Weights Method)
    if len(Img.shape) == 3 and Img.shape[2] >= 3:
        Img = 0.2989 * Img[:, :, 0] + 0.5870 * Img[:, :, 1] + 0.1140 * Img[:, :, 2]

    # Invert if background is light (MNIST expects black bg, white digit)
    BG = (Img[0, 0] + Img[-1, 0] + Img[0, -1] + Img[-1, -1]) / 4
    if BG > 0.5: Img = 1 - Img

    return Img.reshape(784, 1) # Flatten (28,28) -> (784,)


# ── Predict Digit (Forward pass through neural network) ──
def Predict(img, weights, biases):
    current = img
    for i in range(len(weights) - 1): # Hidden layers
        z = weights[i] @ current + biases[i]
        current = 1 / (1 + np.exp(-z)) # Sigmoid activation

    z = weights[-1] @ current + biases[-1] # Output layer
    z -= np.max(z) # Prevent overflow
    o = np.exp(z) / np.sum(np.exp(z)) # Softmax
    return o.flatten()

# ── Load Weights On Startup ──
BASE_DIR = pathlib.Path(__file__).parent
MODEL_PATH = BASE_DIR / "Weights/model_params_sigmoid_1.npz"
Weights, Biases = Load_Model_Weights(MODEL_PATH)


# ── API: Predict digit from uploaded image ──
@app.post("/predict")
async def predict_route(image: UploadFile = File(...)):
    Img_Bytes = await image.read()
    try:
        Img = Process_Image(Img_Bytes)
        confidence = Predict(Img, Weights, Biases)
        prediction = int(np.argmax(confidence)) # Index of highest confidence = predicted digit
        return {"prediction": prediction, "confidence": confidence.tolist()}
    except Exception as e:
        print(e)
        raise HTTPException(status_code=400, detail="Could not process the image. Please try a different one.")


# ── API: Fetch image from external URL (proxy to avoid CORS) ──
@app.get("/fetch-image")
async def fetch_image(url: str):
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, follow_redirects=True, timeout=10)
        return Response(content=resp.content, media_type=resp.headers.get("content-type", "image/png"))
    except httpx.TimeoutException:
        raise HTTPException(status_code=408, detail="The image took too long to load. Try again.")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not fetch the image. Check the URL and try again.")


# ── Serve Frontend (must be AFTER all API routes) ──
app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")

#if __name__ == "__main__":
#    uvicorn.run("App:app", host="0.0.0.0")