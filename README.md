# GTSRB Sign Recognition

Classifies traffic sign images into the 43 GTSRB classes with MobileNetV2 transfer learning, through a Streamlit dashboard or OpenCV scripts.

**Authors:** Aya Achi and Anass Ait Lahcen  
**Supervisor:** Pr. Lachkar  
**School:** ENSA Tanger

| Home | Image |
|---|---|
| ![Home page with the key figures](docs/screenshots/home.png) | ![A stop sign recognised on the Image page](docs/screenshots/image.png) |

![Performance page comparing v2 and v1](docs/screenshots/performance.png)

## Model

- **Architecture:** MobileNetV2 pretrained on ImageNet with a small classifier head: global average pooling, dropout 0.3, dense 256 (ReLU), dropout 0.2, softmax
- **Input:** 224×224 RGB, scaled to [-1, 1]
- **Output:** 43 GTSRB classes, listed in [models/labels.json](models/labels.json)
- **Weights:** [models/best_model_v2.h5](models/best_model_v2.h5) (v2, used by default) and [models/best_model.h5](models/best_model.h5) (v1), both included in this repository

| | v1 | v2 |
|---|---|---|
| MobileNetV2 base | Frozen | Trained in two stages: head only, then the top 50 layers fine-tuned |
| Augmentation | Horizontal flip, rotation ±36°, zoom, shift, brightness, contrast | Rotation ±10°, zoom, shift, brightness, contrast (no flip) |
| Class weights | None | Square-root balanced |

To use v1 in the dashboard and scripts, set `SIGN_MODEL` before starting them:

```bash
export SIGN_MODEL=best_model.h5        # PowerShell: $env:SIGN_MODEL = "best_model.h5"
```

## Results

**92.69% accuracy on the official GTSRB test set (12,630 images), with a macro F1 of 0.8828.** This is the main result: none of these images were used for training or tuning.

On our internal split (5,882 images), v2 reaches 98.66%. That score is optimistic, because the split is a random 15% of the GTSRB training images and can contain near-copies of training photos.

| Test set | Images | v1 accuracy | v2 accuracy | v1 macro F1 | v2 macro F1 |
|---|---|---|---|---|---|
| **Official GTSRB test set** | 12,630 | 77.54% | **92.69%** | 0.7085 | **0.8828** |
| Internal split (optimistic) | 5,882 | 93.44% | 98.66% | 0.9390 | 0.9908 |

Left/right signs on the official test set. Recall is the share of each sign's images that were recognised; "mirrored" counts images predicted as the opposite direction:

| Sign | Images | v1 recall | v2 recall | v1 mirrored | v2 mirrored |
|---|---|---|---|---|---|
| Curve Left | 60 | **68.3%** | 46.7% | 12 | 30 |
| Curve Right | 90 | 51.1% | **74.4%** | 34 | 17 |
| Turn Left | 120 | 82.5% | **99.2%** | 13 | 1 |
| Turn Right | 210 | 41.4% | **77.6%** | 98 | 46 |
| Straight or Left | 60 | 11.7% | **46.7%** | 28 | 23 |
| Straight or Right | 120 | 50.0% | **67.5%** | 25 | 18 |
| Keep Left | 90 | 43.3% | **72.2%** | 38 | 17 |
| Keep Right | 690 | 90.4% | **95.7%** | 16 | 1 |

Details for v2:

- Official test set: [confusion matrix](results/plots/confusion_matrix_v2_official.png), [classification report](results/reports/classification_report_v2_official.txt)
- Internal split: [confusion matrix](results/plots/confusion_matrix_v2.png), [classification report](results/reports/classification_report_v2.txt)
- [Training curves](results/plots/training_curves_v2.png)

The v1 files are in the same folders, without `_v2` in the name.

## Install

Requires Python 3.10 or newer. Run all commands from the repository root.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, clone into a short path such as `C:\dev`: TensorFlow contains very long file names, and the install can fail in deeply nested folders.

## Run

Dashboard, then open http://localhost:8501:

```bash
streamlit run main.py
```

Webcam in an OpenCV window (Q = quit, S = screenshot, P = pause, R = reset):

```bash
python realtime/webcam_detection.py --camera 0
```

Video file:

```bash
python realtime/video_detection.py --input my_video.mp4 --output annotated.mp4
```

## Train or evaluate again (optional)

The dataset is not included. Download [GTSRB from Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and extract it into `dataset/downloads/GTSRB`, then:

```bash
python training/preprocess.py --src dataset/downloads/GTSRB/Train
python training/evaluate.py --model best_model_v2.h5 --dataset internal
python training/train.py --output best_model_v3.h5
```

Without `--output`, training overwrites `models/best_model_v2.h5`. It never writes to `models/best_model.h5`.

For the official test set, download `GTSRB_Final_Test_Images.zip` and `GTSRB_Final_Test_GT.zip` from the [GTSRB archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) and extract both into `dataset/official_test`, so that it contains `GT-final_test.csv` and `GTSRB/Final_Test/Images`. Then:

```bash
python training/evaluate.py --model best_model_v2.h5 --dataset official
```

## Project structure

```
main.py          Streamlit dashboard entry point
app/             Config, model definition, predictor and dashboard pages
realtime/        Webcam and video scripts (OpenCV)
training/        Preprocessing, augmentation, training and evaluation
models/          Trained models (v1 and v2) and class labels
docs/            Screenshots
results/         Training curves, confusion matrix and reports
notebooks/       Data exploration script
```

## Limitations

- **No sign localization:** the model classifies the whole frame, so the sign should fill most of the image. The box drawn on results is only a frame border.
- **German signs:** it was trained on GTSRB (German) signs, not Moroccan ones.
- **Left/right confusion:** v2 was trained without horizontal flips and mixes up left and right less often than v1 (153 mirrored predictions instead of 264, out of 1,440 left/right signs in the official test set), but the problem is not solved. Curve Left got worse: v2 recognises 46.7% of them, against 68.3% for v1.
- **Webcam:** live webcam use has not been tested on a physical camera.
- **Speed:** CPU inference takes about 95 ms per image (median over 300 images on an Intel Core i5-10310U, see [latency_v2.json](results/reports/latency_v2.json)).
- **Test split:** GTSRB contains many near-identical photos of the same sign, and a random split can place them in both training and test data, so the internal accuracy is optimistic. v2 drops from 98.66% on the internal split to 92.69% on the official test set.

## License

MIT, see [LICENSE](LICENSE).
