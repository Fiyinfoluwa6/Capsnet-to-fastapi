"""Smoke test: send 200 MNIST test digits through the API and report accuracy.

Needs only the serving dependencies (api/requirements.txt) plus httpx.
    python -m api.test_api
"""
import io
import os
import urllib.request

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.app import app

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_PATH = os.environ.get("MNIST_PATH", os.path.expanduser("~/.keras/datasets/mnist.npz"))


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


if not os.path.exists(MNIST_PATH):
    os.makedirs(os.path.dirname(MNIST_PATH), exist_ok=True)
    urllib.request.urlretrieve(MNIST_URL, MNIST_PATH)
with np.load(MNIST_PATH) as d:
    x, y = d["x_test"][:200], d["y_test"][:200]

client = TestClient(app)
assert client.get("/health").json()["status"] == "ok"

correct = sum(
    client.post("/predict", files={"file": ("d.png", png(x[i]), "image/png")}).json()["digit"] == int(y[i])
    for i in range(len(x))
)
print("API accuracy on 200 test digits:", correct / len(x))
assert correct / len(x) > 0.97

# A large black-on-white digit (like a drawing) should be auto-inverted and resized.
big = Image.fromarray(255 - x[0]).resize((280, 280))
buf = io.BytesIO()
big.save(buf, "PNG")
r = client.post("/predict?reconstruction=true", files={"file": ("d.png", buf.getvalue())}).json()
print("inverted large image ->", r["digit"], "expected", int(y[0]), "| reconstruction returned:", "reconstruction_png_base64" in r)
assert r["digit"] == int(y[0])

status = client.post("/predict", files={"file": ("x.txt", b"hello")}).status_code
print("non-image upload ->", status)
assert status == 400
print("OK")
