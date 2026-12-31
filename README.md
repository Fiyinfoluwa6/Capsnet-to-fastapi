# Capsnet-to-fastapi

A Capsule Network trained on handwritten digits (MNIST) and served as a web API with FastAPI.

- **Model:** CapsNet from [Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules* (NIPS 2017)](https://arxiv.org/abs/1710.09829), ported to TensorFlow 2.15
- **Accuracy:** 99.22% on the 10,000 MNIST test images (78 errors) after 5 epochs on CPU
- **Serving:** FastAPI + TFLite (LiteRT runtime), about 145 MB RAM and about 11 ms per request
- **Drawing app:** open the server's root URL (`/`) and draw a digit with your mouse or finger
- **Live API:** https://capsnet-api.onrender.com (interactive docs at [`/docs`](https://capsnet-api.onrender.com/docs))

Contents:
[Drawing app](#drawing-app) ·
[Quick start](#quick-start) ·
[API reference](#api-reference) ·
[How a capsule network works](#how-a-capsule-network-works) ·
[Training](#training) ·
[Results](#results) ·
[Run locally](#run-the-api-locally) ·
[Deploy on Render](#deploy-on-render) ·
[Repo layout](#repository-layout) ·
[Limitations](#limitations) ·
[Credits](#credits-and-license)

---

## Drawing app

Open the server's root URL, for example `http://localhost:8000/` or `https://<your-service>.onrender.com/`. Then draw a digit with your mouse, or with a finger on a phone. The prediction updates each time you lift the pen. You can also untick that option and press **Predict**.

![Drawing app](docs/drawing-app.png)

The page shows the predicted digit, all ten capsule lengths as bars, the 28×28 image actually sent to the model, and the decoder's reconstruction.

**MNIST-style preprocessing in the browser.** MNIST digits are about 20 px tall and centered by center of mass in a 28×28 square. A freehand drawing usually isn't, so before sending it the page (`api/static/index.html`):
1. crops the drawing to the bounding box of the ink,
2. scales it so its longest side is 20 px, keeping the aspect ratio,
3. shifts it so its center of mass sits at the center of the 28×28 image.

Without these steps, small or off-center drawings are misread much more often. The `/predict` endpoint itself is unchanged.

The page is a single HTML file with no build step and no external libraries. FastAPI serves it from the same origin as the API, so no CORS setup is needed.

---

## Quick start

**In a browser:** open https://capsnet-api.onrender.com/docs, then click **POST /predict**, **Try it out**, choose an image, and click **Execute**.

**With curl:**
```bash
curl -F "file=@digit.png" https://capsnet-api.onrender.com/predict
```
```json
{
  "digit": 0,
  "confidence": 0.8889,
  "capsule_lengths": {"0": 0.8889, "1": 0.0257, "2": 0.1087, "3": 0.01, "4": 0.0463,
                      "5": 0.1828, "6": 0.0038, "7": 0.0153, "8": 0.0309, "9": 0.0655}
}
```

**No digit image at hand?** This saves the first five MNIST test digits (7, 2, 1, 0, 4) as `digit0.png` to `digit4.png`. It needs `numpy` and `pillow`:
```bash
python -c "import urllib.request,numpy as np;from PIL import Image;urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz','m.npz');x=np.load('m.npz')['x_test'];[Image.fromarray(x[i]).save(f'digit{i}.png') for i in range(5)]"
curl -F "file=@digit0.png" https://capsnet-api.onrender.com/predict
```

**From Python:**
```python
import requests
with open("digit.png", "rb") as f:
    r = requests.post("https://capsnet-api.onrender.com/predict", files={"file": f})
print(r.json()["digit"])
```

The service runs on Render's free plan, which sleeps after 15 minutes without traffic. The first request after a pause can take up to about a minute while it wakes up.

---

## API reference

### `GET /health`
Returns `{"status": "ok", "model": "weights/capsnet.tflite"}`. Render uses it as the health check.

### `POST /predict`
Upload one image as multipart form field `file`.

| Query parameter | Type | Default | Meaning |
|---|---|---|---|
| `reconstruction` | bool | `false` | Also return the decoder's rebuilt 28×28 image as a base64 PNG |

**Input handling.** Any format Pillow can read works (PNG, JPEG, BMP, and so on), up to 5 MB. Before prediction, the image is:
1. converted to grayscale,
2. inverted if the border is light, because MNIST digits are white on black, so a black-on-white drawing still works,
3. resized to 28×28 and scaled to the range [0, 1].

**Response fields:**

| Field | Meaning |
|---|---|
| `digit` | Predicted digit: the digit capsule with the longest vector |
| `confidence` | Length of that capsule, in [0, 1]. Above 0.9 is a confident match (the training target) |
| `capsule_lengths` | Length of every digit capsule. Each one is an independent presence score, so they do **not** add up to 1 the way softmax probabilities do |
| `reconstruction_png_base64` | Only when `reconstruction=true`. The decoder's rebuild of the image from the winning capsule |

**Errors:** `400` if the file isn't a readable image, `413` if it's over 5 MB, `422` if the `file` field is missing.

**Save the reconstruction:**
```bash
curl -s -F "file=@digit.png" "https://capsnet-api.onrender.com/predict?reconstruction=true" \
  | python -c "import sys,json,base64;open('recon.png','wb').write(base64.b64decode(json.load(sys.stdin)['reconstruction_png_base64']))"
```

**Tips for your own drawings:** draw one digit, centered, with thick strokes on a plain background, and leave some margin around it. The model has only seen MNIST-style digits, so photos with clutter, several digits, or letters give meaningless answers. Low `confidence` is a hint that the input doesn't look like any digit.

---

## How a capsule network works

A neuron in a normal CNN outputs one number that says how strongly a feature is present. A **capsule** outputs a **vector**:
- its **length** (0 to 1) is the probability that the thing it detects is present,
- its **direction** encodes *how* it appears: stroke thickness, slant, width, position.

CNNs use max-pooling, which keeps the strongest activation and throws away where it was. CapsNet replaces pooling with **routing by agreement**. Low-level parts vote on what the whole object should look like, and the votes that agree get more weight.

### Architecture

```
image 28×28×1
  │  Conv2D 256 filters, 9×9, ReLU                 → 20×20×256
  │  PrimaryCaps: Conv2D 256 filters, 9×9, stride 2 → 6×6×256
  │     reshape to 1152 capsules × 8 dims, squash
  │  DigitCaps: dynamic routing (3 iterations)     → 10 capsules × 16 dims
  │  Length                                        → 10 scores  ← prediction
  └─ Decoder (masked digit capsule, 160 → 512 → 1024 → 784, sigmoid) → 28×28 reconstruction
```
The model has 8,215,568 trainable parameters: 5.33M in the two conv layers, 1.47M in the DigitCaps `W`, and 1.4M in the decoder.

### The steps
1. **Squash.** This non-linearity keeps a vector's direction and maps its length into [0, 1):
   `v = (|s|² / (1 + |s|²)) · s / |s|`. Short vectors shrink toward 0 and long ones approach 1.
2. **Predictions (votes).** Each of the 1,152 primary capsules `uᵢ` multiplies its vector by a learned 16×8 matrix `Wᵢⱼ` for each digit `j`. The result `ûⱼ|ᵢ = Wᵢⱼ uᵢ` is "what digit `j` should look like, according to part `i`". In code this is `tf.einsum('nidk,bik->bnid', W, u)`.
3. **Dynamic routing.** This runs 3 times:
   - The routing logits `b` start at 0.
   - The coupling `c = softmax(b)` is taken over the digits, so each part divides its output among the digits.
   - Each digit capsule is `vⱼ = squash(Σᵢ cᵢⱼ ûⱼ|ᵢ)`.
   - Agreement is added to the logits: `bᵢⱼ += ûⱼ|ᵢ · vⱼ`. Parts whose vote agrees with the result send more of their output there on the next pass.
4. **Margin loss.** For each digit `k`:
   `Lₖ = Tₖ·max(0, 0.9 − |vₖ|)² + 0.5·(1 − Tₖ)·max(0, |vₖ| − 0.1)²`.
   The correct capsule is pushed above 0.9 and the others below 0.1.
5. **Reconstruction.**
   - All capsules except the correct one are zeroed out. During training "correct" means the true label; during prediction it means the longest capsule.
   - A small decoder rebuilds the image from what's left.
   - Its MSE loss, weighted by 0.392, forces the 16 dimensions to describe what the digit looks like.

### What the 16 dimensions encode
Each row of the image below is one of the 16 dimensions of the "5" capsule. Along the row, that dimension is shifted from −0.25 to +0.25 and the result is decoded. Different rows change stroke thickness, width, slant, and local shape:

![Latent manipulation of digit 5](docs/manipulate-5.png)

Below, the top five rows are real test digits and the bottom five are the decoder's reconstructions from the winning capsule:

![Real vs reconstructed](docs/real_and_recon.png)

---

## Training

### Training notebook

[`notebooks/train_capsnet.ipynb`](notebooks/train_capsnet.ipynb) walks through the whole training process with explanations: installing the libraries, the MNIST dataset, each capsule building block, the losses, training, evaluation, and the TFLite export.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fiyinfoluwa6/Capsnet-to-fastapi/blob/main/notebooks/train_capsnet.ipynb)

The notebook defines the model with plain TensorFlow ops, so it runs on both Keras 2 (TensorFlow 2.15) and Keras 3 (tested on TensorFlow 2.22, as on Colab). Set `QUICK_RUN = True` in the settings cell for a one-minute test run.

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt     # TensorFlow 2.15 (CPU), Keras 2.15, numpy<2, scipy, pandas, matplotlib, pillow
cd training
python capsulenet.py --epochs 5 --save_dir ./result   # MNIST downloads automatically (11 MB)
```
Run `python capsulenet.py -h` to see all options. With a GPU, install `tensorflow==2.15.*` instead of `tensorflow-cpu`.

### Hyperparameters used

| Setting | Value | CLI flag |
|---|---|---|
| Epochs | 5 | `--epochs` |
| Batch size | 100 (600 steps per epoch) | `--batch_size` |
| Optimizer | Adam, initial learning rate 0.001 | `--lr` |
| LR schedule | × 0.9 every epoch (`lr = 0.001 · 0.9^epoch`) | `--lr_decay` |
| Routing iterations | 3 | `--routings` |
| Reconstruction loss weight | 0.392 (= 0.0005 × 784, MSE equivalent of the paper's SSE weight) | `--lam_recon` |
| Data augmentation | random shifts of up to 10% (about 2 px) in each direction | `--shift_fraction` |
| DigitCaps `W` init | RandomNormal(stddev = 0.01) | in code |
| Hardware | 8-core CPU, no GPU: about 280 s per epoch, 23 min total | |

### Outputs (in `--save_dir`)
- `trained_model.h5`: final weights of the training model
- `weights-XX.weights.h5`: a checkpoint each time test accuracy improves
- `log.csv`: per-epoch metrics
- `tensorboard-logs/`: TensorBoard logs (`tensorboard --logdir result/tensorboard-logs`)

### Evaluate
```bash
cd training
python capsulenet.py -t -w ../weights/trained_model.h5 --digit 5 --save_dir ./eval
```
This prints the test accuracy and writes `real_and_recon.png` and `manipulate-5.png`.

### Export for serving
The API serves a TFLite version of the model so it doesn't need TensorFlow at runtime. After retraining, regenerate it from the repo root:
```bash
python -m api.export_tflite --weights training/result/trained_model.h5 --out weights/capsnet.tflite
```
On the 1,000 test images checked, the TFLite outputs differ from Keras by at most 4×10⁻⁷ and the predictions are identical.

### Changes from the original TF1 code
The training code comes from [XifengGuo/CapsNet-Keras](https://github.com/XifengGuo/CapsNet-Keras), which targets Keras 2.0 and TF 1.x. To make it run and learn on TF 2.15:

1. **Routing math rewritten with `tf.einsum`.** The original used `K.map_fn` and `K.batch_dot`, whose shape rules changed in newer Keras, so the layer crashed. The einsum version computes the same thing and is easier to read.
2. **DigitCaps initializer changed to `RandomNormal(stddev=0.01)`.** On Keras 2.15, `glorot_uniform` computes its fan-in and fan-out from the 4D `W` tensor (10×1152×16×8). The resulting weights are so small that every capsule's output is near zero. The margin loss then stays fixed at 0.809, and accuracy stays at about 10% (chance). With the new init, accuracy reaches 95% within 100 batches.
3. **Renamed APIs:** `Adam(learning_rate=)`, `model.fit` instead of `fit_generator`, `next(generator)`, `tf.nn.softmax(axis=)`, the `val_capsnet_accuracy` checkpoint monitor, and the `.weights.h5` checkpoint suffix.

---

## Results

![Training curves](docs/training_curves.png)

| Epoch | LR | Train acc | Test acc | Test margin loss | Test recon MSE |
|---|---|---|---|---|---|
| 1 | 0.00100 | 87.75% | 98.65% | 0.0246 | 0.0512 |
| 2 | 0.00090 | 98.05% | 98.73% | 0.0204 | 0.0444 |
| 3 | 0.00081 | 98.56% | 99.16% | 0.0121 | 0.0383 |
| 4 | 0.00073 | 98.77% | 99.17% | 0.0110 | 0.0342 |
| 5 | 0.00066 | 98.94% | **99.22%** | 0.0112 | 0.0321 |

Train accuracy is lower than test accuracy because the training images are randomly shifted. The full log is in [`docs/training_log.csv`](docs/training_log.csv).

**Per-digit test accuracy:**

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 99.49 | 99.65 | 99.90 | 99.31 | 99.49 | 99.66 | 98.02 | 98.54 | 98.97 | 99.11 |

**Confusion matrix** (rows are the true digit, columns the predicted digit):
```
        0     1     2     3     4     5     6     7     8     9
0     975     0     0     1     0     1     1     1     0     1
1       0  1131     2     1     0     0     0     1     0     0
2       1     0  1031     0     0     0     0     0     0     0
3       0     0     1  1003     0     6     0     0     0     0
4       0     0     1     0   977     0     2     0     0     2
5       0     0     0     2     0   889     0     1     0     0
6       4     2     2     0     2     9   939     0     0     0
7       0     1    11     1     1     0     0  1013     0     1
8       0     0     1     2     2     2     0     1   964     2
9       0     0     1     0     6     2     0     0     0  1000
```
The most common mistakes are 7 → 2 (11 times), 6 → 5 (9), 3 → 5 (6) and 9 → 4 (6).

**Comparison:** the original repo reports 99.66% after 50 epochs on a GPU, and the paper reports 99.75%. Training longer should close most of the gap: test accuracy was still rising at epoch 5.

---

## Run the API locally

```bash
python -m venv .venv-api && source .venv-api/bin/activate
pip install -r api/requirements.txt          # ai-edge-litert, numpy<2, pillow, fastapi, uvicorn, python-multipart
uvicorn api.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/ to draw, http://localhost:8000/docs for the API, or:
curl -F "file=@digit.png" localhost:8000/predict
```
Set the environment variable `CAPSNET_MODEL` to serve a different `.tflite` file. The default is `weights/capsnet.tflite`.

**Smoke test.** This sends 200 MNIST test digits plus an inverted large image and a non-image upload through the app. It expects 200/200 correct, the inverted image read correctly, and a 400 for the non-image:
```bash
pip install httpx
python -m api.test_api        # set MNIST_PATH=/some/writable/mnist.npz if ~/.keras is read-only
```

**Docker:**
```bash
docker build -t capsnet-api .
docker run -p 8000:8000 capsnet-api
```
The image contains only the API code and `weights/capsnet.tflite`. It doesn't include TensorFlow, the training code, or the `.h5` file.

### Why TFLite?
The first version of the API loaded the Keras model with full TensorFlow, which used about 690 MB of RAM. Render's Free and $7 plans have 512 MB, so it would have run out of memory. Serving the TFLite export with the `ai-edge-litert` runtime changes this:

| | TensorFlow | TFLite / LiteRT |
|---|---|---|
| Peak RAM | 690 MB | 144 MB |
| Time per request (CPU, 1 thread) | about 55 ms | about 11 ms |
| Python environment size | 1.6 GB | 250 MB |

---

## Deploy on Render

`render.yaml` defines a free-plan Docker web service called `capsnet-api` with a `/health` check and auto-deploy on push.

1. Push this repo to GitHub.
2. In the [Render dashboard](https://dashboard.render.com), choose **New → Blueprint** and select the repo.
3. Click **Apply**. Render builds the `Dockerfile`, sets `$PORT` (the container listens on it), and gives you a URL like `https://capsnet-api.onrender.com`.
4. Check it: `curl https://<your-service>.onrender.com/health`

To update the model, retrain, re-export `weights/capsnet.tflite`, and push. Render redeploys automatically.

---

## Repository layout

```
├── api/
│   ├── app.py              FastAPI app: / (drawing page), /health, /predict (TFLite + LiteRT)
│   ├── static/index.html   Drawing page (canvas + MNIST-style preprocessing)
│   ├── export_tflite.py    Convert Keras .h5 weights to .tflite
│   ├── test_api.py         Smoke test (no TensorFlow needed)
│   └── requirements.txt    Serving dependencies
├── training/
│   ├── capsulelayers.py    Length, Mask, squash, CapsuleLayer (dynamic routing), PrimaryCap
│   ├── capsulenet.py       Model definition, margin loss, train / test / latent manipulation CLI
│   ├── utils.py            Plotting helpers
│   └── requirements.txt    Training dependencies (TensorFlow 2.15)
├── weights/
│   ├── trained_model.h5    Keras weights, 99.22% test accuracy (33 MB)
│   └── capsnet.tflite      Serving model (33 MB)
├── notebooks/
│   └── train_capsnet.ipynb  Step-by-step training notebook (Colab-ready)
├── docs/                   Training log, curves, reconstruction and manipulation images
├── Dockerfile              Slim serving image
├── render.yaml             Render blueprint
└── LICENSE                 MIT
```

---

## Limitations

- **Digits only.** The model knows the ten MNIST classes. It can't say "not a digit", and any image gets *some* digit. Use `confidence` (capsule length) as a rough out-of-distribution signal.
- **MNIST style.** It works best on a single centered digit with thick strokes. The drawing page crops and centers drawings for you, but images posted straight to `/predict` are only resized. Off-center, thin, or very small digits sent that way are less reliable.
- **No separate validation set.** Following the original code, the test set doubles as the validation set for checkpointing. The reported numbers come from the final epoch, which was also the best one.
- **Short training run.** It ran for 5 epochs compared with 50 in the original repo.
- **Public and unauthenticated.** The API has no auth or rate limiting. Add them before exposing it anywhere sensitive.
- **Free-tier cold starts.** The first request after an idle period can be slow.

---

## Credits and license

- Paper: Sara Sabour, Nicholas Frosst, Geoffrey E. Hinton, [*Dynamic Routing Between Capsules*](https://arxiv.org/abs/1710.09829), NIPS 2017.
- Original Keras implementation: [Xifeng Guo, CapsNet-Keras](https://github.com/XifengGuo/CapsNet-Keras), MIT License. This repo builds on it through the fork [Fiyinfoluwa6/CapsNet-Keras](https://github.com/Fiyinfoluwa6/CapsNet-Keras).
- MIT License, see [LICENSE](LICENSE).
