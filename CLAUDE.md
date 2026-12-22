# CLAUDE.md: Food Calorie Estimator

This project recognizes a dish in a photo and estimates its nutrition. The user uploads one photo and gets the dish name, a usual portion (grams), and a range of calories, protein, fat, and carbohydrates. The user can correct the dish and the portion.

- **Dataset:** Food-101, 101 dishes from around the world, one label per photo.
- **Model:** ConvNeXt-Tiny image classifier, trained on a Kaggle GPU and served as ONNX on a CPU.
- **Nutrition:** a table built from public food composition databases, `data/nutrition/food101.csv`.
- **Focus of this repo:** data, training, evaluation, the nutrition table, and the small API that serves the model. The page is in the portfolio site's repo.

## Main Rules

These rules override every design decision below.

1. **Verify before relying on it.** Confirm the size, classes, license, and download method of a source on its own page, and record them in [Data Sources](#data-sources) before use.
2. **Do not invent numbers.** Do not guess nutrition values, metrics, or dataset statistics. Every kcal value must trace to one named table entry; every metric must come from a script run in this repo.
3. **Do not work around blocked access.** If a data host is blocked or needs a login, stop and ask the user to download the files to `data/raw/`.
4. **Respect licenses.** Record the license of every source. Exclude sources without a clear license from published artifacts, or ask the user.
5. **Watch storage.** Ask before downloading more than 1 GB.
6. **Ask only at checkpoints.** Otherwise keep working and record decisions in the [Decision Log](#decision-log).
7. **Keep it reproducible.** Use one command per stage, pinned dependency versions, fixed seeds, configuration in files (no paths in code), and small tests for the nutrition lookup and the API.
8. **Do not store user images.** No database, no upload folder, no photos in logs, no localStorage. Photos exist only in memory while the request is processed.
9. **Be honest in the UI and README.** Show the estimate range, the size of the evaluation set, and failure examples. Do not claim calorie accuracy anywhere.
10. **Do not publish Food-101 photos.** Their license allows *scientific fair use* only, so keep them off the page, out of the README, and out of git.
11. **Do not push or deploy before the user approves.** A push to `main` of the site repo deploys the site immediately.

## Scope

**Included:**

- One image dataset (Food-101) with all 101 classes.
- One dish per photo, with the top three guesses.
- The usual portion per dish from a written source, adjustable by the user.
- Calories, protein, fat, and carbohydrates per dish from a traceable table entry.
- One page with one route: upload, result, corrections, and an explanation of the method.
- An evaluation report: metrics per class, model comparison, failure examples.

**Out of scope:**

- Several dishes in one photo, boxes on the photo, and adding dishes manually.
- Medical or diet advice, claims about diabetes or weight loss, user accounts.
- Any additional page (history, food diary, dashboard, separate method page).
- A second image dataset. Do not merge datasets.
- Drinks, packaged food, barcodes, restaurant menus, and recipe recognition.
- Validating portions and calories: there is no set of weighed food photos.

**Product principle:** show an estimate with its range, not a single exact number, and let the user correct it.

## Workflow

Data, evaluation, the nutrition table, and the app run locally. Only training runs on Kaggle.

| Step | Command | Output |
| --- | --- | --- |
| Audit the photos | `python -m src.run 01` | `reports/food101_pairs.csv` |
| Split the data and build the Kaggle notebook | `python -m src.run 02` | `configs/food101_split.json`, `reports/food101_split_counts.csv`, notebook 03 |
| Train both models | Run `notebooks/03_train_on_kaggle.ipynb` on Kaggle | `models/food101/` (downloaded by the user) |
| Build the nutrition table | `python -m src.run 04` | `data/nutrition/food101.csv` |
| Evaluate and export | `python -m src.run 05` | `reports/evaluation.md`, `reports/evaluation.json`, `models/classifier.onnx` |

- Use the local environment `.venv` (Python 3.11) with the pinned `requirements.txt`.
- Keep notebooks thin: reusable logic lives in tested modules in `src/`; notebooks only call it and show results.
- Each notebook must run top to bottom in a fresh kernel. Clear outputs before committing; executed copies stay local in `reports/notebooks/`.
- Do not edit notebook 03 by hand. Change `src/classify.py` or `src/kaggle.py`, then run `python -m src.kaggle`.
- After changing the nutrition table, rewrite `estimate_reference.json` in the site repo (see the README of its test folder).
- After running step 05, copy `reports/evaluation.json` to the page's component folder.
- Run `ruff check .` and `python -m pytest -q` after every change.

## System Overview

1. **Name the dish** (backend): ConvNeXt-Tiny returns the top three classes with their confidence.
2. **Assume a usual portion:** the portion comes from a written source. It is **not** measured from the photo.
3. **Look up nutrition:** each class maps to one table entry; grams are multiplied by the values per 100 g.
4. **User correction** (frontend): the user changes the dish or the grams, and the page recalculates at once.

Step 1 runs in a stateless FastAPI backend without a database. Steps 2 and 3 are deterministic and run in both the backend and the browser.

## Data

- Read photos directly from the zip with `src/food101.py`; do not extract it.
- Keep the official test photos (25,250) unchanged. Validation photos come from the official training photos.

| Part | Photos | Per class |
| --- | --- | --- |
| Training | 68,030 | 664 to 675 |
| Validation | 7,575 | 75 |
| Test (official) | 25,250 | 250 |

## Model

| | A | B (used) |
| --- | --- | --- |
| Architecture | EfficientNet-B0 | ConvNeXt-Tiny |
| First guess right, validation | 84.3% | 85.9% |
| ONNX size | 15.0 MB | 55.9 MB |
| Median time per photo, laptop CPU | 21.5 ms | 91.5 ms |

- **Input:** RGB photo, short side resized to 256 px, center crop of 224 px.
- **Training:** both models start from torchvision's ImageNet weights; settings are in decision 37.
- **Serving:** ONNX Runtime on CPU, with a budget of a few seconds per photo.
- **Confidence threshold:** 0.55. Below it, show the dish as "Unsure" with the top three guesses; never drop it silently.
- **Weights:** commit only `models/classifier.onnx` and `models/classifier.json`. Training output in `models/food101/` stays local.

## Nutrition Table and Portions

Calories come from a table lookup, never from the model. Calories and portions are rough estimates, and the page must say so.

- Edit `configs/food101_nutrition.yaml`, not the CSV, and do not fill in values from memory.
- Give every dish one method: `direct` (matching entry), `recipe` (weighted ingredients), or `proxy` (closest entry, marked as such on the page).
- The build flags rows whose kcal differ by more than 15 percent from the Atwater calculation (4, 9, and 4 kcal per gram of protein, fat, and carbohydrates).
- It also flags differences of more than 25 percent from CIQUAL, the second source.
- Every portion needs a written source. Without one, leave the dish uncounted and let the user enter the weight; do not guess.
- Do not estimate grams from the photo; without weighed data the result cannot be tested.
- Show kcal as a range from 0.7 to 1.3 times the chosen portion. This is a design assumption, not a measurement.
- State next to the calories that sauces, absorbed oil, and hidden ingredients cannot be seen.

## Backend API

A small FastAPI app in `backend/`, without GPU or database.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/analyze` | One photo in the form field `image` (JPEG, PNG, WebP, max 8 MB). Returns the image size, `items` (always one dish), the total, and versions. |
| `GET /api/foods` | All 101 dishes with values per 100 g, usual portion, and source, so the page can recalculate. |
| `GET /api/health` | Versions of the model, dataset, and nutrition table. |

The item in `analyze` has the class id, name, confidence, `uncertain` flag, top three `alternatives`, and `estimate` (null when the dish has no portion). The response never contains the image.

- Process photos in memory, then discard them. Nothing is written to disk or logged.
- Validate the type from the file content, reject images that are too large or corrupt, and remove EXIF location.
- Allow CORS only for `https://satyamahinsa.my.id`, `https://www.satyamahinsa.my.id`, and local dev origins. Keep the rate limit.
- Never fall back to the fake model automatically; it must be asked for with `FOOD_RECOGNIZER=fake`.
- Run it locally with `python -m uvicorn backend.app.main:app --port 7860 --no-access-log`.

## Page

The page is in the site repo (`portfolio-website`) on the branch `food-calorie-estimator`, at `/projects/food-calorie-estimator`. It is one scrolling page in English.

- **Order:** introduction with the model results, upload with a scan animation, result, explanation of the method.
- **Result:** top three guesses, the meal (calories, protein, fat, carbohydrates, portion), and details about the photo, in the same order on phone and desktop.
- **Corrections:** pick one of the three guesses, search the 101 names, use the portion slider or buttons (half, one, one and a half), or type the grams.
- Do not change other pages of the site. Add a project card or link only after approval.
- Read the site repo's `AGENTS.md` before writing code there, and follow its existing design.
- No client-side storage. Reloading clears everything.
- Downscale photos in the browser to max 1024 px on the longest side, which also removes metadata. Send them only to `analyze`.
- Never show a blank screen: cover loading, error, and a server that is waking up.
- Always show "rough estimate, not validated, not medical advice" near the calories.
- Accessibility: keyboard use, visible focus, alt text, contrast of at least 4.5:1, and labels that do not rely on color alone.
- Take every published number from `evaluation.json`; do not type numbers by hand.
- Do not lower the site's Lighthouse score.

## Evaluation

Results on the 25,250 official test photos, run once after the model and threshold were fixed:

| Measure | Result |
| --- | --- |
| First guess right | 89.8% (95% interval: 89.5% to 90.2%) |
| Right dish in the top three | 96.5% |
| Photos marked "Unsure" | 6.0% |
| First guess right when the model is sure | 93.1% |

- Choose models and thresholds on the validation photos only. Do not tune anything on the test photos.
- Report every number, including bad ones. `reports/evaluation.md` is generated by code; do not edit it by hand.
- **Not measured:** the accuracy of portions and calories against real weights, and how the model handles photos of other dishes. State this in the README and on the page.

## Repository Structure

```text
food-calorie-estimator/
  README.md, LICENSE, CLAUDE.md
  requirements.txt, pyproject.toml
  notebooks/       01_audit_data.ipynb ... 05_evaluate_and_export.ipynb
  src/             reusable modules and tests/
  configs/         food101_nutrition.yaml, food101_split.json, failure_causes.yaml
  data/            nutrition/food101.csv; raw/ and processed/ are local only
  models/          classifier.onnx and classifier.json; food101/ (training output) is local only
  tests/           checks of the data, the model, and the published numbers
  backend/         everything for the API: app/, tests/, Dockerfile
  reports/         evaluation.md and its numbers; notebooks/ and dataset photos are local only
  .github/workflows/ci.yml
```

The page and its tests in the site repo:

```text
src/app/projects/food-calorie-estimator/page.tsx
src/components/food-calorie-estimator/
tests/food-calorie-estimator/     has its own package; its README explains how to run it
```

## Status

Done locally: data audit and split, training, nutrition table, evaluation and export, backend, and the page.

Still open, in this order:

1. The user reviews the flagged nutrition rows: takoyaki without a portion, 5 borrowed portions, and differences from CIQUAL.
2. **Checkpoint: design.** Show phone and desktop screenshots (375 px and 1280 px) and get approval.
3. Checks before the first push: production build of the site, Docker image, and Lighthouse before and after.
4. **Checkpoint: commit and push**, only after approval.
5. Deployment:
   - Backend: a Docker-based Hugging Face Space on the free CPU tier. Check its current limits and sleep behavior first.
   - Page: the site's existing deployment path, with the backend URL in `NEXT_PUBLIC_FOOD_CALORIE_ESTIMATOR_API`.
   - If the free tier is too slow, reduce the model first. Ask the user before any paid option.
6. Portfolio package: demo GIF, a 60-second recording, 3 screenshots, and the text for the project card.

## Definition of Done

- [ ] Every step except training runs locally from the notebooks, top to bottom in a fresh kernel.
- [ ] The page works on phone and desktop, also while the backend is waking up.
- [ ] Every dish has a traceable nutrition row and a sourced portion, or is shown as not counted yet.
- [ ] The evaluation report has metrics per class, the model comparison, ten failure examples, and the statement that portions and calories are not validated.
- [ ] All data sources are listed with license and attribution in the repo and on the page.
- [ ] No user images are stored or logged on the server or in the browser.
- [ ] A fresh clone runs locally by following the README in less than 15 minutes of active work (excluding downloads).
- [ ] CI is green, and other pages of the site are unchanged.

## Data Sources

Verified on 2026-12-17 by opening the original pages or files. Files in `data/raw/` are not in the repo.

### Images: Food-101

| | |
| --- | --- |
| Name | Food Images (Food-101), repackaged by K Scott Mader, version 5 |
| URL | https://www.kaggle.com/datasets/kmader/food41 |
| Origin | https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ (Bossard et al., ETH Zurich, 2014) |
| License | "Data files © Original Authors". Photos are from Foodspotting; use beyond *scientific fair use* must be negotiated with the photo owners |
| Size | 5,693,808,106 bytes; 101,000 JPG photos, 101 classes, exactly 1,000 photos per class |
| Location | `data/raw/food101/food41.zip` (git-ignored) |
| Checksum | MD5 `569366a874fa4943b65eb28746749b0f`, matches the server. SHA-256 `57de1f85143d187ea85e3aa42e8c2cbc5dbe7314dac706d36c0bf077e8ec9029` |

- The official split is in `meta/meta/`: 75,750 training (750 per class) and 25,250 test (250 per class). No file name appears in both, and every listed file exists.
- 2,000 random photos were opened: none corrupt, all RGB with a longest side of 512 px.
- The zip also contains 11 `.h5` files with downscaled copies of the photos (about 0.7 GB); they are not needed.

### Nutrition and Portions

| Source | Used for | License | File in `data/raw/nutrition/` |
| --- | --- | --- | --- |
| [USDA FNDDS 2021-2023](https://fdc.nal.usda.gov/download-datasets), released 2024-10-31 | Nutrition values for 94 classes and "Quantity not specified" portion weights | CC0 1.0 | `fndds/FoodData_Central_survey_food_json_2024-10-31.zip` |
| [ANSES-CIQUAL 2020](https://ciqual.anses.fr/) | beef_carpaccio, croque_madame, foie_gras, macarons, panna_cotta; also the second comparison | Licence Ouverte / Etalab 2.0 (source must be named) | `ciqual2020/*.json` (responses of the site's search service, stored as is; the official 2020 download returns 404) |
| [Health Canada, Nutrient Value of Some Common Foods 2008, Table 12](https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/nutrient-data/table-12-mixed-dishes-nutrient-value-some-common-foods-2008.html) | Poutine (250 mL = 165 g, 380 kcal) | May be used when Health Canada is named | `cnf/table12_mixed_dishes.html` |
| [MEXT, Standard Tables of Food Composition in Japan (8th edition)](https://www.mext.go.jp/a_menu/syokuhinseibun/mext_01110.html) | Takoyaki, through okonomiyaki (食品番号 18053) | Japanese government standard terms of use (compatible with CC BY 4.0, source must be named) | `mext/mext.xlsx` |

Attribution required on the page: USDA FoodData Central; ANSES-CIQUAL 2020; Health Canada; MEXT. Photo dataset: Bossard, Guillaumin, Van Gool, "Food-101 – Mining Discriminative Components with Random Forests", ECCV 2014.

## Decision Log

In chronological order. Newer decisions override older ones. Missing numbers are notes that no longer apply.

- **8.** **Uploads stay in memory.** Starlette writes uploads over 1 MB to a temporary file; the limit is raised and guarded by a test.
- **23.** **Site integration** (name chosen by the user).
  - Site: Next.js 16.4.6 App Router, React 19, Tailwind 4.
  - One route and its components in the site repo, on the local branch `food-calorie-estimator`.
  - Page tests have their own package so the site gets no new dependencies.
- **30.** **Food-101 as the dataset** (user request), for its global coverage and 101,000 photos. It has one label per photo, so the model is a classifier and knows only these 101 dishes.
- **31.** **Photo license.** Food-101 is limited to *scientific fair use*. The user accepts this risk.
- **32.** **Downloaded from Kaggle** (`kmader/food41`) by the user. The zip is not extracted, so it stays 5.7 GB on disk; the user approved this size.
- **33.** **Duplicate photos**: 64-bit dHash (at most 6 bits apart), then a correlation of at least 0.95 between 16x16 grayscale images.
  - Pairs with a correlation of 0.953 were still visibly the same photo, so the threshold was not raised.
  - Result: 152 pairs, of which 52 cross training and test, and 3 have different class labels.
- **34.** **Split.** The official test photos, checked manually by the dataset creators, are unchanged.
  - 145 photos were removed from the official training data (87 copies, 52 duplicates of test photos, 6 with double labels).
  - 75 photos per class (seed 0) were then set aside for validation. List in `configs/food101_split.json`.
- **35.** **Wrong labels are not cleaned.**
  - Of 60 random training photos, about 3 to 5 looked wrong or doubtful (visual review, not a measured number).
  - Cleaning 68,030 photos one by one is not feasible; it is recorded as a limitation.
  - Validation labels contain the same errors, so final numbers are reported on the official test photos.
- **36.** **Training on Kaggle, not the laptop** (user request).
  - On the laptop, one EfficientNet-B0 epoch takes about 2.5 hours (measured: 0.133 seconds per photo, excluding photo reading).
  - Kaggle offers a free T4 GPU with a 12-hour session limit.
  - The Kaggle notebook is built from `src/classify.py`, so it runs the same code that is tested on the laptop.
- **37.** **Training settings**, the same for both models:
  - 224 px, AdamW, label smoothing 0.1, cosine learning rate with 1 warm-up epoch.
  - RandomResizedCrop + flip + TrivialAugment on training data only.
  - Training stops when validation accuracy does not improve for 4 epochs (max 30).
  - Batch size and learning rate are common values, not tuned.
  - The torchvision weights follow the ImageNet terms.
- **38.** **Nutrition table**: 94 classes from USDA FNDDS, 5 from CIQUAL, 1 from Health Canada, 1 from MEXT.
  - Methods: 90 direct, 9 proxy, 2 recipe.
  - Portions: 95 from the same entry, 5 from a similar USDA entry, none yet for takoyaki.
- **39.** **Second comparison** = the top CIQUAL search result for the class name (41 classes have one). 17 differ by more than 25 percent, mostly because the result is not the same dish (e.g. Caesar sauce for caesar_salad).
- **40.** **One process per GPU, without `nn.DataParallel`.**
  - The first Kaggle attempt (T4 x2) crashed about 20 seconds into training with `CUDA error: misaligned address`. The exact cause is not proven.
  - Each model now trains on its own GPU and in its own process.
  - Every epoch is saved in `last.pt`. If a process dies, training resumes with safer settings; `result.json` records the settings finally used.
- **41.** **Training results (2026-12-17).** A stopped by itself at epoch 29 (best: 25). B reached the 30-epoch limit with epoch 30 as its best, so longer training might still improve it slightly.
- **42.** **Model B (ConvNeXt-Tiny) is used**, chosen by the user (2026-12-18). On validation, its paired advantage over A is 1.5 points (range 0.8 to 2.2). It is slower and larger. Comparison: `reports/food101_compare_val.json`.
- **43.** **Confidence threshold 0.55**: the lowest threshold on validation at which "sure" guesses are right at least 90 percent of the time (design choice). On validation, 91.5 percent of photos pass.
- **44.** **The official test photos were run once**, after the model and threshold were fixed. A first attempt stopped midway without showing any number, so the retry changed nothing.
- **45.** **One dish per photo.** The `analyze` response is still an `items` list, with one entry.
- **47.** **Executed notebook copies stay local**, because notebooks 01, 02, and 05 show Food-101 photos.
- **48.** **Nutrition sources on the page**: each dish links to its entry. CIQUAL has no link per entry, so its code is shown. Takoyaki uses okonomiyaki (MEXT 18053) as the closest substitute.
- **49.** **Results cover only the dish in the photo** (user request, 2026-12-18).
  - There is no button to add a dish and no Details button: protein, fat, and carbohydrates show directly.
  - Results appear after the scan line crosses the photo once (about 2.8 seconds); "Time to answer" remains the server's actual response time.
- **51.** **Repo structure** (approved by the user, 2026-12-22) follows the waste-sorter project: no `docs/` folder, README in English, and code under the MIT license.
- **52.** **The ONNX model is in the repo** (user decision, 2026-12-22).
  - Weights are stored in 16-bit (`store_half` in `src/classify.py`), so the file is below GitHub's 100 MB limit.
  - Its output is identical to the 32-bit version on 303 random test photos.
  - The README states that the MIT license does not cover the weights, because the training photos are limited to *scientific fair use*; the user accepts the risk.
- **53.** **The API stays in this repo** (user decision, 2026-12-22), so that the model, nutrition table, `src/recognize.py`, and `src/nutrition.py` need no copies. All its files and tests are in `backend/`.
- **54.** **This file describes only the current project** (user request, 2026-12-22). Plans for earlier datasets and models were removed.
