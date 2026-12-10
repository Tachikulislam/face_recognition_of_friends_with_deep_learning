# Face Recognition of Friends with Deep Learning

A CPU-only face recognition system that identifies five friends in everyday photos, including group photos, and labels everyone else as **Unknown**. The project covers the full machine learning lifecycle: data processing, modelling, training, evaluation, deployment and monitoring, with experiment tracking in MLflow.

- **Closed set of 5 people plus an "Unknown" decision**, so strangers are not forced into a friend's name.
- **Leak-free evaluation**: near-duplicate photos are grouped before splitting, and holdout photos that look like training photos are removed.
- **Web app (Gradio)** that draws a labelled box on every face in an uploaded photo.
- **Monitoring loop**: every prediction is logged, and real names are added by hand to measure accuracy on new photos.
- Runs on a normal laptop CPU (no GPU needed).

## Results at a Glance

| Test | Data | Result |
|---|---|---|
| 5-fold cross-validation | 238 known photos | **1.000 accuracy** (0 errors) |
| Holdout (evaluated once) | 73 photos: 58 known and 15 of an unknown person | **57 of 58** known photos correct, 0 wrong names. **12 of 15** unknown photos rejected. 6-class accuracy 0.945 |
| Field test (new group photos) | 6 photos, 33 faces labelled by hand | **19 of 21** friends correct, 0 wrong names. **12 of 12** outsiders rejected |

The weakest part of the system is rejecting unknown people. See [Limitations](#limitations).

## How It Works

```
Photo
  -> MTCNN face detection
  -> square face crop (25 % margin), resized to 160 x 160
  -> FaceNet embedding (512 numbers)
  -> Logistic Regression (probability for each of the 5 friends)
  -> highest probability >= 0.75 ? friend's name : "Unknown"

Faces smaller than 60 px are reported as "Face too small".
```

| Component | Role | Trained in this project? |
|---|---|---|
| MTCNN | Finds faces in a photo | No (pretrained) |
| FaceNet (InceptionResnetV1, VGGFace2) | Turns a face into 512 numbers | No (pretrained) |
| Logistic Regression | Maps the 512 numbers to one of 5 friends | **Yes** (238 photos) |
| Confidence threshold (0.75) | Decides when to answer "Unknown" | Chosen with out-of-fold predictions and one unknown person |

## ML Lifecycle

| Stage | Notebook | What is done |
|---|---|---|
| 1. Data processing | `01_trainer.ipynb` | Face crop, manual review, near-duplicate grouping, leak removal, 5-fold split |
| 2. Model | `01_trainer.ipynb` | FaceNet embeddings saved once, Logistic Regression classifier |
| 3. Training | `01_trainer.ipynb` | 5-fold training with out-of-fold predictions, parameters logged to MLflow |
| 4. Evaluation | `01_trainer.ipynb` | Threshold selection, final model, one-time holdout test, results logged to MLflow |
| 5. Deployment | `02_deployment.ipynb` | Loads `models/`, `identify()` function, Gradio web app |
| 6. Monitoring | `03_monitoring.ipynb` | Prediction log, real names, field accuracy report |

`00_smoke_test.ipynb` is a one-time environment check (imports and CPU speed).

## Data

| Set | Photos | Used for |
|---|---|---|
| Training, known | 238 (Ammar 19, Fahim 58, Rafiul 24, Tachikul 109, Tausif 28) | Training and 5-fold cross-validation |
| Unknown person A | 7 | Choosing the threshold only. Never used for training |
| Holdout | 73 (58 known and 15 of unknown person B) | Final test, evaluated once |

**Preparation steps**

1. **Cleaning:** fixed EXIF rotation, converted to RGB, limited the longest side to 1280 px, removed exact duplicates (MD5 hash). 3 duplicates were removed.
2. **Face crop:** MTCNN finds the largest face and saves a square 224 x 224 crop with a 25 % margin. 1 training photo had no detectable face.
3. **Manual review:** 4 training crops were removed (1 crop showed hands instead of a face, 3 were near-duplicates).
4. **Near-duplicate groups:** photos of the same person with a similarity of 0.92 or more (ImageNet ResNet18 features) are put in one group. The 238 known photos form 131 groups.
5. **Holdout leak check:** 4 holdout photos that looked like training photos of the same person were removed (77 to 73).
6. **Split:** `StratifiedGroupKFold` with 5 folds and seed 42. Every fold has every person, and no group appears in two folds.

## Model Selection

Two approaches were compared with 5-fold cross-validation.

| Approach                                                        | Out-of-fold accuracy | Worst fold |
|-----------------------------------------------------------------|---|---|
| ResNet18 (ImageNet), fine-tuned with PyTorch Lightning (Kaggle) | 0.92 to 0.93 | 0.74 to 0.76 |
| **FaceNet (VGGFace2) embeddings + Logistic Regression (CPU)**   | **1.000** | 1.000 |

The fine-tuned ResNet18 failed mostly on photos from a session it had not seen, which is consistent with it using background and clothing instead of the face. FaceNet was trained for identity, handles these photos correctly, and trains in seconds on a CPU. It became the final model. The ResNet18 experiment was run in Colab and is not part of the local pipeline.

**Unknown handling.** A softmax classifier always picks one of the 5 friends, so a confidence threshold is needed. On out-of-fold predictions, 99.6 % of known photos score 0.75 or higher, and all 7 photos of unknown person A score 0.645 or lower. The threshold of **0.75** was fixed before the holdout was tested.

## Evaluation

### Cross-validation (238 photos)
All 5 folds scored 1.000. Out-of-fold predictions come from models that never saw the photo.

### Holdout (73 photos, evaluated once)

| Result | Count |
|---|---|
| Known photos with the right name | 57 of 58 |
| Known photos given another friend's name | 0 |
| Known photos called Unknown | 1 (a face rotated sideways, confidence 0.667) |
| Unknown person B rejected | 12 of 15 |
| Unknown person B called a friend | 3 (confidence 0.77 to 0.84) |

Per person: Ammar 13/13, Fahim 10/10, Rafiul 13/13, Tachikul 8/9, Tausif 13/13.

For all 15 photos of unknown person B, the closest training photo for 13 of them belonged to the largest class (Tachikul, 46 % of the training photos). Two of the three wrong answers come from almost the same photo, so they are two distinct errors, not three.

### Field test (new photos)
Six new photos with 37 faces were run through the web app. The author labelled each face by hand, and 4 uncertain faces were skipped, leaving 33.

| Result | Count |
|---|---|
| Friends with the right name | 19 of 21 |
| Friends given another friend's name | 0 |
| Outsiders rejected | 12 of 12 (11 by the threshold, 1 by the size rule) |
| Outsiders called a friend | 0 |

The 2 missed friends were faces of 50 and 53 px, blocked by the minimum face size rule. The closest outsider scored 0.744, just under the 0.75 threshold.

## Deployment

`02_deployment.ipynb` loads `models/logreg.joblib` and `models/meta.json` (class order, threshold, minimum face size) and starts a Gradio app at `http://127.0.0.1:7860`. Upload a photo and the app returns:

- the photo with a numbered box on every face (green = recognised friend, red = Unknown, gray = face too small)
- a table with name, top guess, confidence and face size

The preprocessing in the app matches training exactly (same crop margin, same resize steps, same normalisation). The app runs only on your own machine (`share=False`).

## Monitoring

Every prediction is written to `monitoring/prediction_log.csv`. The log stores the photo file name, face number, prediction, top guess, confidence, face size and a confidence band. **No image is saved.**

| Band | Meaning |
|---|---|
| `confident` | A friend's name was given |
| `review` | Unknown, but confidence between 0.50 and 0.75 (close to the threshold) |
| `unknown` | Unknown, confidence below 0.50 |
| `too_small` | Face smaller than 60 px |
| `no_face` | No face found |

**Workflow**
1. Upload new photos in the app.
2. Run the monitoring cell in `03_monitoring.ipynb`. It adds a blank row for every new face to `monitoring/true_names.csv`.
3. Open `true_names.csv`, fill the `true_name` column (a friend's name, `Unknown`, or `skip`) and save.
4. Run the cell again to get the field accuracy report: right names, wrong names, outsiders rejected, accuracy by band and by face size, and faces close to the threshold.

Mistakes found here are the training data for the next model version.

## Experiment Tracking (MLflow)

Experiment `face-recognition-friends`, run `facenet-logreg-5fold`, stored in a local SQLite database.

- **11 parameters:** embedder, classifier, folds, seed, duplicate threshold, photo counts, `C`, class weight, max iterations, threshold
- **12 metrics:** fold accuracy, out-of-fold accuracy (overall and per person), known photos kept at the threshold, unknown photos rejected, holdout metrics
- **Artifacts:** `logreg.joblib`, `meta.json`, `oof.npz`, `holdout_result.csv`, and the logged `logreg-model`

```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Project Structure

```
face_mlops/
├── 00_smoke_test.ipynb      environment check (imports, CPU speed)
├── 01_trainer.ipynb         data, model, training, evaluation, MLflow
├── 02_deployment.ipynb      model loading and Gradio app
├── 03_monitoring.ipynb      prediction log and field accuracy
├── models/                  logreg.joblib, meta.json            (not in Git)
├── artifacts/               embeddings, predictions, results    (not in Git)
├── monitoring/              prediction log, true names          (not in Git)
├── Data/                    photos and labels.csv               (not in Git)
├── mlflow.db, mlruns/       experiment tracking                 (not in Git)
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

**Requirements:** Python 3.14 (tested), CPU only. Measured on 4 CPU threads: face crop for 327 photos took 102 seconds, embeddings for 318 faces took 26 seconds, and one new photo takes about half a second plus 0.1 second per face.

```
pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```

`facenet-pytorch` is installed with `--no-deps` because its pinned dependencies conflict with a current PyTorch.

**Data format.** Put the data in `Data/dataset_clean/` and `Data/holdout_clean/`. Each folder has an `images/` folder and a `labels.csv` with the columns `name, image, role, orig_w, orig_h`. The `role` column is `known` or `unknown`.

**Run order**
1. `01_trainer.ipynb`, top to bottom. This creates `models/`, `artifacts/` and the MLflow run.
2. `02_deployment.ipynb` to start the app.
3. `03_monitoring.ipynb` after uploading photos.

The first run downloads the FaceNet weights (about 107 MB) and the ResNet18 weights used for duplicate detection (about 45 MB).

## Key Findings

1. **Pretrained face embeddings beat a fine-tuned general CNN on a tiny dataset.** The identity model ignored backgrounds that the ImageNet model relied on.
2. **Photos from the same session must stay in the same fold.** Without grouping, near-duplicates would inflate every validation score.
3. **High confidence is not proof of correctness.** One unknown person was called a friend with confidence 0.84.
4. **Field monitoring shows what offline tests cannot**, such as the effect of small faces and crowded backgrounds.

## Limitations

- **Small dataset.** 5 people and 238 photos, with a large imbalance (109 photos for one person, 19 for another). Adding a new friend requires retraining.
- **Unknown-person rejection is the weak point.** The threshold was calibrated with one unknown person (7 photos, about 3 distinct scenes). On the holdout, 3 of 15 photos of another unknown person were called a friend, and in the field the closest outsider scored 0.744 against a threshold of 0.75. The margin is thin.
- **The holdout is not fully fresh.** It was inspected during the Colab experiments before the local run, and the local run reproduced the same numbers. The field test is the only fully new test, and it is small (6 photos, 33 faces, labelled by the author).
- **Minimum face size (60 px) is a trade-off.** It blocks unreliable small faces but blocked 2 correct answers in the field test.
- **Sideways or heavily rotated faces** are often answered with "Unknown".
- **Labelling for monitoring is manual.**
- **Model files are Python pickles** (`joblib`). Only load model files that you created yourself.

## Future Work

- Collect photos of many more unknown people (different ages, glasses, beards) and use them to calibrate the threshold. Evaluate on a separate set of unknown people.
- Add a distance-based unknown signal (nearest neighbour similarity) next to the classifier probability.
- Retrain with the mistakes found in monitoring and compare model versions in MLflow.
- Add a small labelling page to the app, and track confidence over time to detect drift.
- Package the app as an API or a container.

## Privacy and Ethics

- The photos, names, predictions and models are private and are excluded from Git (see `.gitignore`).
- The app runs locally and does not upload photos. The monitoring log stores no images.
- Use photos of other people only with their permission.
- This system is a learning project. It is not suitable for security or for identifying strangers.

## Tech Stack

Python, PyTorch, facenet-pytorch (MTCNN and FaceNet), scikit-learn, PyTorch Lightning (ResNet18 baseline, Colab), MLflow, Gradio, pandas, Pillow, Jupyter.

## Authors

Built by a team of five for **CSE 478: Neural Network and Fuzzy Systems Lab** (Fall 2026), Dept. of CSE, Bangladesh University of Business and Technology (BUBT), Dhaka.

| Member | Work |
|---|---|
| Tachikul Islam | FaceNet and logistic regression model, monitoring, MLflow |
| Tousif Tamim | ResNet18 baseline, evaluation, Gradio app and deployment |
| Md Fahim Rahman Sefa | Photo collection and consent |
| Ammar Bin Qasem | Data cleaning and face cropping |
| Ullash Ahmed | Duplicate grouping, data split, report writing |
