# Deepfake Detection

Academic project that classifies uploaded videos as **real** or **fake** using a TensorFlow/Keras pipeline trained on a FaceForensics++ subset.

## Architecture

1. **MTCNN** — face detection and cropping (first frame bbox tracked across frames)
2. **InceptionV3** — ImageNet-pretrained feature extraction (2048-d per frame)
3. **GRU classifier** — sequence model over up to 20 frames → binary softmax

Class vocabulary: `fake` (index 0), `real` (index 1).

## Model artifacts

| File | Purpose |
|------|---------|
| `my_model.keras` | Full saved model used by the inference app |
| `video_classifier.weights.h5` | Weights-only checkpoint from training |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+ and network access on first run (ImageNet weights download).

## Run

Two terminals are needed for the full demo:

```bash
# Terminal 1 — static informational site
python -m http.server 8000
# Open http://localhost:8000/main.html

# Terminal 2 — Gradio inference app
python app.py
# Open http://127.0.0.1:7860
```

## Retraining

1. Download the [FaceForensics++](https://github.com/ondyari/FaceForensics) dataset and place it at `./data/FF++/` with `fake/` and `real/` subfolders, **or** set the environment variable:

   ```bash
   export FFPP_DIR=/path/to/FF++
   ```

2. Open and run [`training.ipynb`](training.ipynb) (canonical training notebook).

3. The notebook saves `video_classifier.weights.h5` and `my_model.keras` in the working directory.

> **Note:** [`80-acc-deep-fake.ipynb`](80-acc-deep-fake.ipynb) is an experimental variant with abandoned PyTorch cells. Use `training.ipynb` for reproducible training.

## Project structure

```
app.py              # Gradio inference application
main.html           # Home / educational content
about.html          # Team and sponsor info
contact.html        # Contact page
styles.css          # Shared stylesheet
training.ipynb      # Model training pipeline
my_model.keras      # Trained classifier
```

## Team

Bhumit Maru, Sahil Madhavi, Akash Majumdar, Kingsley Nadar — Father Agnel Polytechnic, Vashi. Sponsored by Aashi Enterprise.
