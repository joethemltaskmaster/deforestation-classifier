# 🛰️ Satellite Intelligence: Deforestation & Land-Cover Classifier

A Streamlit app that classifies Sentinel-2 satellite tiles into 10 land-cover
types (EuroSAT) using a fine-tuned ResNet-50 — a lightweight building block
for spotting forest loss and land-use change from satellite imagery.
Originally prototyped as a single Colab notebook, refactored here into a
modular, deployment-ready Python package.

## What it does

- **Predict tab** — upload one or more satellite tiles and get a predicted
  land-cover class, confidence score, and full class-probability breakdown
  per image. Upload a batch from the same region and get a land-cover
  breakdown chart plus a "forest share of this batch" metric — a simple
  proxy for forest coverage.
- **Model Performance tab** — training/validation loss and accuracy curves,
  plus overall and per-class test-set precision/recall/F1, read from the
  artifacts saved by `train.py`.
- **About tab** — the 10 EuroSAT classes with short descriptions.

## Why training is a separate script

Fine-tuning a ResNet-50 over multiple epochs on ~27,000 images is too slow
and too resource-heavy for Streamlit Community Cloud's CPU-only,
session-limited environment. So this project splits **training** (`train.py`,
run once, ideally with a GPU) from **serving** (`app.py`, lightweight
inference only) — the standard pattern for deploying deep-learning models
behind a web UI.

## Project structure

```
deforestation-classifier/
├── app.py              # Streamlit entry point — Predict / Performance / About tabs
├── train.py             # Standalone training script (run locally/Colab, not in the app)
├── config.py             # Constants: paths, image size, split ratios, hyperparameters
├── preprocessing.py       # EuroSAT loading, transforms, train/val/test splitting
├── models.py               # Model architecture, training loop, evaluation, checkpointing, inference
├── analysis.py              # Domain stats: class distribution, confusion matrix, land-cover breakdown
├── visualization.py          # All Plotly chart builders
├── components.py              # Reusable Streamlit UI pieces (header, uploaders, prediction cards)
├── utils.py                    # Small generic helpers (seeding, image decoding)
├── requirements.txt
├── data/                        # EuroSAT download lands here (gitignored — ~2GB)
├── artifacts/                    # Saved checkpoint, training history, evaluation JSON (gitignored)
└── assets/                        # Logos / static images for the app, if any
```

Each module has a single responsibility: `preprocessing.py` only prepares
tensors, `models.py` only touches the PyTorch model, `analysis.py` only
computes summary tables, `visualization.py` only builds charts, and `app.py`
only wires the UI together. Change the model architecture without touching
the charts, or restyle a chart without touching training logic.

### Class list

`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`,
`Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake` — `Forest` is
the class this app treats as the deforestation-relevant one; the batch
"forest share" metric is the proportion of uploaded tiles predicted as
`Forest`.

## Running locally

### 1. Train a model (once)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Downloads EuroSAT (~2GB) on first run, trains for 10 epochs by default
python train.py --epochs 10 --batch-size 32 --lr 0.001
```

This writes three files to `artifacts/`:
- `eurosat_resnet50.pth` — the trained checkpoint (weights + class names)
- `training_history.json` — per-epoch loss/accuracy
- `test_evaluation.json` — held-out test-set metrics

A GPU makes this dramatically faster; on CPU-only, expect it to take a
while for the full EuroSAT dataset.

### 2. Run the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`). The
app looks for `artifacts/eurosat_resnet50.pth` automatically; if it's not
there, use the **"Or upload a .pth checkpoint"** uploader in the sidebar.

## Deploying to Streamlit Community Cloud

1. Push this project to a GitHub repo with `app.py` at the root (or note
   its path if nested).
2. **Get a checkpoint into the deployed app.** `artifacts/*.pth` is
   gitignored by default because a ResNet-50 checkpoint (~90–100MB) sits
   right at GitHub's file-size comfort zone. Pick one:
   - **Git LFS** — track `artifacts/*.pth` with Git LFS and commit it.
   - **Cloud storage** — host the checkpoint (S3, GCS, Hugging Face Hub,
     etc.) and add a small download step at app startup.
   - **Manual upload** — skip committing it at all; every user (or you,
     once per session) uploads the `.pth` file via the sidebar uploader.
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click **New app**, select your repo/branch, and set the main
   file path to `app.py`.
4. Deploy. Streamlit Cloud installs everything in `requirements.txt`
   automatically. Note: Community Cloud is CPU-only, so `torch.cuda.is_available()`
   will correctly fall back to CPU for inference — this is expected and fine
   for serving predictions (just not for training).

### Notes for deployment

- Disk writes on Streamlit Community Cloud don't persist across
  redeploys/restarts, so `artifacts/uploaded_checkpoint.pth` (written when a
  user uploads a checkpoint through the sidebar) is session-scoped, not
  permanent storage.
- `@st.cache_resource` on the model loader means the checkpoint is only
  read from disk once per unique path, not on every rerun.

## Extending

- **New land-cover dataset or classes?** Update `EUROSAT_CLASS_DESCRIPTIONS`
  and `FOREST_CLASSES` in `config.py`, and point `preprocessing.py` at the
  new dataset loader.
- **New model architecture?** Add a `build_*` function to `models.py`
  alongside `build_model`, and swap it into `train_model`/`load_checkpoint`.
- **New chart?** Add a function to `visualization.py` and call it from `app.py`.
- **New domain metric?** (e.g. year-over-year forest-loss comparison) Add it
  to `analysis.py` and surface it in the Predict or Performance tab.
