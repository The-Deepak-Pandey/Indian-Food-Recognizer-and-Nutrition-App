# Indian Food Recognizer + DP Naturals Web App

[![CI](https://github.com/The-Deepak-Pandey/Indian-Food-Recognizer-and-Nutrition-App/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Deepak-Pandey/Indian-Food-Recognizer-and-Nutrition-App/actions/workflows/ci.yml)

Upload a photo of an Indian dish and get its name, an estimate of its calories and macronutrients, and colour-coded allergen badges. The classifier is DINOv2-L adapted with LoRA to 80 Indian dishes, with extra heads for diet and course. A Flask app serves it locally.

<p align="center"><img src="workingDemo/Testing1.png" width="520" alt="The app recognising paneer butter masala in a mess thali, with nutrition cards and allergen badges"></p>

A course project at IIIT Hyderabad. The [report](main.pdf) describes the method and the experiments, and the [video playlist](https://youtube.com/playlist?list=PLMqLBapRfbLbrU1-Y75Jjjxns4l3r5l7r&si=k-gIqBbB95EyMuCD) shows the app.

## Results

All models are scored on the same 400 test images: 5 for each of the 80 dishes, never used for training or for picking a model.

| Model | Test top-1 | Test top-5 |
|---|---|---|
| DINOv2-L + LoRA, original run (report) | **87.0%** | 96.75% |
| DINOv2-L + LoRA, retrained with `src/train.py` (the model in this repository) | **86.75%** | 96.75% |
| ConvNeXt-V2-Base, fully fine-tuned (report) | 82.5% | |
| EfficientNet-B3, fully fine-tuned (report) | 74.25% | |

With 400 test images, a score of 87% is uncertain by about ±3.3 points (95% interval), so the two DINOv2 runs are within noise of each other. The retrained model was trained on a Kaggle T4 with corrected diet and course labels (see below). Its best validation epoch was 18 of 23, at 87.0%.

**Calibrated confidence.** The raw model is overconfident. Dividing its scores by a temperature fitted on the validation images (0.738 for the original run) cut the expected calibration error from 0.128 to 0.047. For the retrained model the temperature was 0.733 and the error fell from 0.118 to 0.042. The app applies the temperature saved with the model, so the confidence it shows, and its "may not be Indian food" warning below 30%, use calibrated probabilities.

**Most confused dishes.** Both runs mix up the same pairs: chicken tikka and chicken tikka masala (6 of 10 test photos in the retrained model), ariselu and adhirasam, basundi and rabri, gulab jamun and ledikeni, sandesh and kalakand. These look nearly identical in photos.

**Photos that are not one of the 80 dishes.** The warning relies on the model's confidence, which catches some of them but not all. On the team's mess photos, the retrained model named chapati (95%), dal tadka (79%) and paneer butter masala (44%), and flagged a plate of beetroot (16%). A screenshot of text, however, came out as chak hao kheer at 38%, above the cut-off.

## Run the app

The trained weights (12 MB) and the nutrition table are in the repository.

```bash
git clone https://github.com/The-Deepak-Pandey/Indian-Food-Recognizer-and-Nutrition-App
cd Indian-Food-Recognizer-and-Nutrition-App/src
pip install -r requirements.txt
python app.py                    # open http://127.0.0.1:5000
```

The first prediction downloads the frozen DINOv2-L weights (1.2 GB) from Hugging Face. On a CPU with 4 threads, loading the model takes about 35 seconds and each photo about 10 seconds. Settings, all optional:

| Variable | Default | Purpose |
|---|---|---|
| `DP_MODEL_CKPT` | `models/dinov2_large_lora.safetensors` | model file, or a full `.pt` checkpoint from `dp_final.ipynb` |
| `DP_NUTRITION_DB` | `data/nutrition/nutrition_db.json` | nutrition and allergen table |
| `DP_DEVICE` | a GPU with 3 GB free, else the CPU | `cpu`, `cuda:0`, ... |
| `DP_T_VAL` | the temperature saved with the model | softmax temperature |
| `DP_OOD_THRESHOLD` | `0.30` | below this confidence, no nutrition is shown |

## How it works

<p align="center"><img src="architecturalDiagrams/Model Architecture Pipeline.png" width="720" alt="Model architecture"></p>

- **Backbone.** DINOv2 ViT-L/14 at 518 × 518 pixels, frozen. LoRA (rank 16) is added to the query and value projections of every attention layer.
- **Pooling and heads.** One learned query attends over the patch tokens. Three linear heads predict the dish (80 classes), the diet (vegetarian, non-vegetarian, vegan) and the course (main course, starter, snack, dessert). Only about 6 million of the 310 million weights are trained.
- **Training.** AdamW at 1e-3 with a cosine schedule, label smoothing, RandAugment, MixUp and CutMix, and early stopping on validation accuracy. The diet and course losses are weighted 0.3 and 0.2.
- **Nutrition and allergens.** The predicted dish is looked up in `data/nutrition/nutrition_db.json`: calorie, carbohydrate, protein and fat ranges per 100 g estimated from IFCT-2017, and peanut, dairy and gluten codes (red: contains, yellow: may contain, green: not present). These are typical values for the dish, not measurements of the photo, and not medical advice.

## Repository layout

```
dp_final.ipynb                 the original end-to-end notebook (training, evaluation, calibration, nutrition table)
dp_baseline_*.ipynb            the ConvNeXt-V2 and EfficientNet-B3 baselines
main.pdf                       the project report
src/
  app.py                       Flask server: /, /predict, /uploads, /history, /health
  model_api.py                 loads the model and the nutrition table, makes predictions
  food_model.py                the network, and saving and loading only its trained weights
  food_data.py, dishes.py      the data split, transforms, MixUp/CutMix, and diet and course labels
  train.py                     training as in the notebook, as a script
  templates/, static/          the web page
models/dinov2_large_lora.safetensors   trained weights, with the class list and temperature
data/nutrition/nutrition_db.json       nutrition, allergens, diet, course and region for the 80 dishes
scripts/build_nutrition_db.py          rebuilds that table
scripts/export_checkpoint.py           turns a 1.2 GB notebook checkpoint into a 12 MB model file
results/                       the original run's summary and confusion matrix
results/retrained/             the retrained model's summary, training history and test predictions
tests/                         tests that run on a CPU without downloads (python -m pytest)
```

## Train it again

Download two Kaggle datasets: the images ([iamsouravbanerjee/indian-food-images-dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset), about 4,000 photos) and the dish table ([nehaprabhavalkar/indian-food-101](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101)). Then:

```bash
cd src
python train.py --images <image folder> --metadata <path to indian_food.csv> --out ../runs/dinov2
```

The split is the notebook's (80/10/10 per dish, seed 42), so it picks the same test images from the same files; `results/retrained/splits.json` lists them. On one Kaggle T4 the retrained model took 4.9 hours: 23 epochs of about 13 minutes, stopped early. Training writes `dinov2_large_lora.safetensors`, `summary.json`, `history.json`, `test_predictions.json` and `splits.json`.

To rebuild the nutrition table: `python scripts/build_nutrition_db.py --metadata <path to indian_food.csv>`.

If you still have the original 1.2 GB checkpoint, the app can load it directly through `DP_MODEL_CKPT`, or you can shrink it to a 12 MB file:

```bash
python scripts/export_checkpoint.py models/dinov2_large_best.pt models/dinov2_large_lora.safetensors --temperature 0.738 --test-top1 0.87
```

## Team

Parth Tokekar, Jay Daulatkar, Jainil Bavishi, Vaibhav Wadhwani, Soham Jahagirdar, Manas Inamdar and Deepak Pandey, IIIT Hyderabad.

### December 2026 update (Vaibhav Wadhwani)

- Made the app runnable from a fresh clone: the repository now includes a 12 MB model file holding only the trained weights, and the nutrition table.
- Retrained the model with `src/train.py`, the notebook's recipe as a script, and recorded its results in `results/retrained/`.
- Fixed the diet, course and region labels. Dish folders use underscores and the dish table uses spaces, so the notebook matched only 35 of 80 dishes by name; a five-letter fallback then gave 4 dishes another dish's labels (chicken tikka became a main course from butter chicken's row) and left 15 with none. All 80 now match exactly.
- The app now uses the calibrated temperature, rejects files that are not images with a clear error, and works with both Transformers 4 and 5 (version 5 renamed DINOv2's attention layers).
- The notebook reads the Gemini key from the environment. Uploaded photos and other files the app creates while running are no longer tracked.
- Added tests and continuous integration.
