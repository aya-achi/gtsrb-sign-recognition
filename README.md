# GTSRB Sign Recognition

Classifies traffic sign images into the 43 GTSRB classes with MobileNetV2 transfer learning, through a Streamlit dashboard or OpenCV scripts.

**Authors:** Aya Achi and Anass Ait Lahcen  
**Supervisor:** Pr. Lachkar  
**School:** ENSA Tanger

## Model

- **Architecture:** MobileNetV2 pretrained on ImageNet (frozen base) with a small classifier head: global average pooling, dropout 0.3, dense 256 (ReLU), dropout 0.2, softmax
- **Input:** 224×224 RGB, scaled to [-1, 1]
- **Output:** 43 GTSRB classes, listed in [models/labels.json](models/labels.json)
- **Weights:** [models/best_model.h5](models/best_model.h5), included in this repository

## Results

**93% test accuracy** on 5,882 held-out GTSRB images (original training report: 93.44%).

- [Confusion matrix](results/plots/confusion_matrix.png)
- [Classification report](results/reports/classification_report.txt) (precision, recall and F1 per class)

The test images are a random 15% split of the GTSRB training images, not the official GTSRB test set.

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
python training/evaluate.py
python training/train.py        # overwrites models/best_model.h5
```

## Project structure

```
main.py          Streamlit dashboard entry point
app/             Config, model definition, predictor and dashboard pages
realtime/        Webcam and video scripts (OpenCV)
training/        Preprocessing, augmentation, training and evaluation
models/          Trained model and class labels
results/         Training curves, confusion matrix and reports
notebooks/       Data exploration script
```

## Limitations

- **No sign localization:** the model classifies the whole frame, so the sign should fill most of the image. The box drawn on results is only a frame border.
- **German signs:** it was trained on GTSRB (German) signs, not Moroccan ones.
- **Left/right confusion:** training augmentation used horizontal flip, which can confuse left and right signs.
- **Webcam:** live webcam use has not been tested on a physical camera.
- **Speed:** CPU inference takes about 110 ms per image.
- **Test split:** GTSRB contains many near-identical photos of the same sign, and a random split can place them in both training and test data, so accuracy on new signs may be lower.

## License

MIT, see [LICENSE](LICENSE).
