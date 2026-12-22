# Food Calorie Estimator

Upload a photo of a dish and get its name, a usual portion, and an editable range of calories, protein, fat, and carbohydrates. The model recognizes 101 dishes from around the world.

This repository holds the data preparation, training, evaluation, and nutrition table, plus the small API that serves the model. The page is part of my [portfolio site](https://github.com/satyamahinsa/portfolio-website) and is not released yet.

> Portions and calories are rough estimates. They have **not been validated** against weighed food, and they are not medical advice.

## Results

Measured on the 25,250 official Food-101 test photos, after the model and the confidence threshold were fixed. Full report: [reports/evaluation.md](reports/evaluation.md).

| Measure | Result |
|---|---:|
| First guess right | 89.8% (95% interval: 89.5% to 90.2%) |
| Right dish in the top 3 | 96.5% |
| Photos marked "unsure" (confidence below 55%) | 6.0% |
| First guess right when the model is sure | 93.1% |

- **Hardest dishes:** steak (65%), pork chop (73%), and foie gras (74%).
- **Confused most often:** filet mignon and steak (63 photos), prime rib and steak (39), chocolate cake and chocolate mousse (38).

## How it works

```text
photo -> browser (shrinks it, drops the metadata) -> POST /api/analyze (FastAPI, in memory)
      -> ConvNeXt-Tiny on ONNX Runtime, CPU -> dish name and top 3 guesses
      -> usual portion x values per 100 g from food101.csv -> calorie range, 0.7 to 1.3 times the portion
      -> the user corrects the dish or the grams, and the page recalculates
```

Photos are never stored: there is no database, upload folder, photo log, or browser storage.

## Model

| Model | First guess right, validation | ONNX size | Median time per photo, laptop CPU |
|---|---:|---:|---:|
| **ConvNeXt-Tiny** (chosen) | 85.9% | 55.9 MB | 91.5 ms |
| EfficientNet-B0 | 84.3% | 15.0 MB | 21.5 ms |

- **Training:** starts from ImageNet weights and runs for 30 epochs on a free Kaggle GPU (Tesla T4, 281 minutes).
- **Input:** RGB photo, short side resized to 256 px, center crop of 224 px.
- **File:** `models/classifier.onnx` stores its weights as 16-bit numbers. The output is identical to the 32-bit file, at half the size.
- **Suitable for** a demo in which the user corrects the result. **Not suitable for** medical or diet advice, or for photos with several dishes.

## Set up

Windows, Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

`src/tests/` checks the code, `tests/` checks the data, the model, and the numbers in this README, and `backend/tests/` checks the API. Tests that need the raw data are skipped when it is missing.

## Reproduce it

| Step | What it does | Needs |
|---|---|---|
| `python -m src.run 01` | Checks the photos and finds duplicates | `data/raw/food101/food41.zip` |
| `python -m src.run 02` | Makes the split and the Kaggle notebook | Step 01 |
| `notebooks/03_train_on_kaggle.ipynb` | Trains both models on Kaggle (about 5 hours) | Step 02 and a Kaggle account |
| `python -m src.run 04` | Builds the nutrition table | Source files in `data/raw/nutrition/` |
| `python -m src.run 05` | Evaluates, sets the threshold, exports to ONNX | Output of step 03 in `models/food101/` |

The raw files are not in this repository. Their sources are listed below, and `CLAUDE.md` gives the exact file names and checksums.

## Data

**Photos:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard, Guillaumin, and Van Gool, "Food-101 – Mining Discriminative Components with Random Forests", ECCV 2014), downloaded from [Kaggle](https://www.kaggle.com/datasets/kmader/food41).

| Part | Photos | Per dish |
|---|---:|---:|
| Training | 68,030 | 664 to 675 |
| Validation, taken from the official training photos | 7,575 | 75 |
| Test, the official test photos | 25,250 | 250 |

The audit found 152 pairs of duplicate photos, 52 of them across training and test. 145 training photos were removed, so no known duplicate is left on both sides. The test photos were not changed.

**Nutrition and portions:** every value in [data/nutrition/food101.csv](data/nutrition/food101.csv) names the table entry it comes from.

| Source | Used for | License |
|---|---|---|
| [USDA FoodData Central, FNDDS 2021-2023](https://fdc.nal.usda.gov/download-datasets) | Most dishes and usual portions | CC0 1.0 |
| [ANSES-CIQUAL 2020](https://ciqual.anses.fr/) | Beef carpaccio, croque madame, foie gras, macarons, panna cotta; second source for comparison | Licence Ouverte / Etalab 2.0 |
| [Health Canada, Nutrient Value of Some Common Foods (2008)](https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/nutrient-data/table-12-mixed-dishes-nutrient-value-some-common-foods-2008.html) | Poutine | Reuse with attribution to Health Canada |
| [MEXT, Standard Tables of Food Composition in Japan, 8th edition](https://www.mext.go.jp/a_menu/syokuhinseibun/mext_01110.html) | Takoyaki, through okonomiyaki | Government of Japan Standard Terms of Use, compatible with CC BY 4.0 |

## Limitations

- **Portions are not measured from the photo**, and the accuracy of grams and calories is unknown, because no weighed food photos were available. For some dishes, the usual portion in the source is a single piece.
- **One dish per photo, 101 dishes in total.** Any other photo still gets the closest dish. How often such photos are marked "unsure" has not been measured.
- **Mostly Western restaurant food.** Asian, African, and Latin American dishes are only partly covered. The photos were shared online around 2014; home photos have not been tested.
- **Some training labels are wrong.** In a visual check of 60 random training photos, about 3 to 5 looked mislabeled or doubtful. The validation photos come from the same set.

## API

`backend/` is a small FastAPI server that runs the model for the page:

```powershell
.venv\Scripts\python -m uvicorn backend.app.main:app --port 7860 --no-access-log
```

| Endpoint | What it does |
|---|---|
| `POST /api/analyze` | One photo in the form field `image` (JPEG, PNG, or WebP, at most 8 MB). Returns the dish, three guesses, and the nutrition range |
| `GET /api/foods` | All 101 dishes with their values per 100 g, usual portion, and source |
| `GET /api/health` | Versions of the model, dataset, and nutrition table |

Or with Docker: `docker build -f backend/Dockerfile -t food-api .`

## Repository structure

```text
├── configs/      # data split, nutrition entries, and causes of the failure examples
├── data/         # nutrition table (raw photos and source files are not included)
├── models/       # ONNX model and its settings
├── notebooks/    # the five steps
├── reports/      # evaluation, generated by notebook 05
├── src/          # shared code and its tests
├── tests/        # checks of the data, the model, and the published numbers
├── backend/      # the API: app, tests, and Dockerfile
└── CLAUDE.md     # detailed project notes and decisions
```

## License

The code is available under the [MIT License](LICENSE). The MIT License does **not** cover:

- **The model weights** in `models/`. They were trained on Food-101, whose photos are limited to scientific fair use, so use them for research and non-commercial demos only.
- **The nutrition data**, which keeps the licenses of its sources.

No Food-101 photo is included in this repository.
