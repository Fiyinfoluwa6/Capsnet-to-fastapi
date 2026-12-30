"""
FastAPI service for a trained CapsNet MNIST model.

Serving uses a TFLite export of the model (see api/export_tflite.py) and the small
LiteRT runtime, so it does not need TensorFlow and fits in about 512 MB of RAM.

Run:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
Env:
    CAPSNET_MODEL  path to the .tflite file (default: weights/capsnet.tflite)
"""
import base64
import io
import os

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_PATH = os.environ.get("CAPSNET_MODEL", "weights/capsnet.tflite")
MAX_BYTES = 5 * 1024 * 1024
INDEX_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")

interpreter = Interpreter(model_path=MODEL_PATH, num_threads=1)
interpreter.allocate_tensors()
_input = interpreter.get_input_details()[0]["index"]
# The eval model has two outputs: capsule lengths [1, 10] and reconstruction [1, 28, 28, 1].
_outputs = {tuple(o["shape"]): o["index"] for o in interpreter.get_output_details()}
_lengths_idx = _outputs[(1, 10)]
_recon_idx = _outputs[(1, 28, 28, 1)]

app = FastAPI(title="CapsNet MNIST API", version="1.2")


def preprocess(raw: bytes) -> np.ndarray:
    """Turn any image into a 28x28 white-digit-on-black array in [0,1], like MNIST."""
    try:
        img = Image.open(io.BytesIO(raw)).convert("L")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a readable image")
    # MNIST digits are light on dark. If the background (border) is light, invert.
    arr = np.asarray(img, dtype=np.float32)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.LANCZOS)
    return (np.asarray(img, dtype=np.float32) / 255.0).reshape(1, 28, 28, 1)


@app.get("/", include_in_schema=False)
def index():
    """Drawing page: draw a digit with the mouse or a finger and see the prediction."""
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  reconstruction: bool = Query(False, description="Return decoder reconstruction as base64 PNG")):
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 5 MB")
    x = preprocess(raw)
    # Runs on the event loop thread, so calls to the shared interpreter never overlap.
    interpreter.set_tensor(_input, x)
    interpreter.invoke()
    lengths = interpreter.get_tensor(_lengths_idx)[0]
    # Capsule lengths are independent "presence" scores in [0,1], not a softmax.
    result = {
        "digit": int(lengths.argmax()),
        "confidence": float(lengths.max()),
        "capsule_lengths": {str(i): round(float(v), 4) for i, v in enumerate(lengths)},
    }
    if reconstruction:
        recon = interpreter.get_tensor(_recon_idx)[0, :, :, 0]
        buf = io.BytesIO()
        Image.fromarray((np.clip(recon, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
        result["reconstruction_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return result
