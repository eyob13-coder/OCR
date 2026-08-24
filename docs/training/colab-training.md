# Training your own OCR model on Google Colab

This replaces Tesseract with a model trained on this project's synthetic data.
Everything runs on the free T4 GPU tier; no local GPU needed.

## What gets built

A CRNN + CTC text-line recognizer (`src/eotc_ocr/recognition/ctc_model.py`)
that reads single text lines at 64px height and outputs Ethiopic text.
The trained checkpoint plugs into the API as the preferred engine.

## Steps

### 1. Generate a dataset locally

```powershell
.\Run_Stage1_Million_Dataset.bat
```

Zip the output folder so it contains `images/` and `labels/` at top level,
then upload it to Google Drive as `eotc_ocr_dataset.zip`.
10k-50k pages is a solid starting size (~2-10 GB).

### 2. Open the notebook

Upload/open `notebooks/train_ocr_colab.ipynb` in Colab
(File > Upload notebook), set `Runtime > Change runtime type > T4 GPU`,
edit the two Drive paths in the config cell, then `Run all`.

### 3. What the notebook does

1. Mounts Drive, unzips the dataset.
2. Clones this repo and imports the recognition modules from it.
3. Runs `scripts/training/prep_line_dataset.py`: crops every annotated line
   (`lines[].bbox_xyxy` -> PNG) paired with its transcript, holds out ~2% of
   whole pages for validation, and builds the CTC charset.
4. Trains CRNN with CTC loss (AdamW, batch 32), evaluating Character Error
   Rate on held-out pages each epoch.
5. Saves checkpoints to Drive after every epoch:
   - `eotc_crnn_best.pt` (lowest validation CER) - **this is the deliverable**
   - `eotc_crnn_last.pt` (resume point)

Free Colab sessions cap around 12h and may disconnect earlier; because every
epoch is checkpointed to Drive you can re-run without losing progress.

### 4. Target quality

For printed synthetic-style pages expect validation CER to fall below ~5%
within a few epochs. When you are satisfied, stop training and take
`eotc_crnn_best.pt`.

## Deploying the model

See [docs/api.md](../api.md#swapping-in-the-trained-model):
set `EOTC_OCR_MODEL_PATH`, add `torch` to the service environment, restart.
The registry prefers your model automatically; Tesseract stays available via
`engine=tesseract`.

## Improving accuracy later

- Add more pages/fonts/degradations via configs in `configs/synthetic/`.
- Fine-tune on real labeled manuscript lines once annotation exists -
  keep the same charset or extend it and continue from `eotc_crnn_last.pt`.
- Track CER per degradation type by tagging val samples from label metadata.
