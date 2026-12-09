# Real-Time Object Detection

A Python object-detection project using YOLO and OpenCV. It supports image, video, and webcam inference, plus a reproducible Week 2 model fine-tuning workflow.

## Project layout

    real-time-object-detection/
    ├── README.md
    ├── app.py
    ├── requirements.txt
    ├── docs/
    │   ├── week1_algorithm_design.md
    │   ├── week2_training_report.md
    │   └── week4_integration_report.md
    ├── notebooks/
    │   ├── README.md
    │   └── week2_yolo_training.ipynb
    ├── src/
    │   ├── detection.py
    │   ├── preprocessing.py
    │   ├── train.py
    │   ├── video_detection.py
    │   └── api.py
    ├── tests/
    │   └── test_api.py
    └── training_logs/
        ├── README.md
        └── RESULTS_TEMPLATE.md

## Setup

Python 3.10 or newer is recommended.

    git clone https://github.com/TanayChaubey/real-time-object-detection.git
    cd real-time-object-detection
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

On Windows, activate the environment with .venv\Scripts\activate.

## Inference

Image:

    python -m src.detection --source path/to/image.jpg --save

Video:

    python -m src.video_detection --source path/to/video.mp4 --save

Webcam:

    python -m src.video_detection --source 0

Press q to stop video or webcam processing.

## Week 2 — Train the detector

The training baseline fine-tunes pretrained YOLO11n weights on the public COCO128 sample dataset using PyTorch through Ultralytics. The first run downloads the checkpoint and dataset.

    python -m src.train

Optional configuration:

    python -m src.train --epochs 50 --imgsz 640 --batch 8 --seed 42

For a constrained machine, lower the batch size:

    python -m src.train --epochs 20 --imgsz 416 --batch 4

For a short CPU smoke test:

    python -m src.train --device cpu --epochs 3 --batch 2

The full documented workflow is in notebooks/week2_yolo_training.ipynb. The methodology, parameters, evaluation metrics, limitations, and improvement plan are in docs/week2_training_report.md.

## Reproducible GitHub Actions training

A hosted CPU training workflow is available at `.github/workflows/week2-training.yml`. A push that changes the training workflow, training script, or requirements on `week4-integration` starts the baseline run; it can also be started manually from the Actions tab. The default run requests 30 epochs and batch size 8. The workflow records the runner environment and uploads the generated run directory (epoch CSV, plots, validation summary, and checkpoints) as an artifact. **Verified run #7 completed 30 epochs and uploaded week2-yolo11n-training-7**; its metrics and evidence are documented in docs/week2_training_report.md. Hosted-run results describe the GitHub runner, not the local MacBook.

## Training outputs

The script writes epoch history, plots, checkpoints, and a JSON summary under runs/week2/yolo11n_coco128 by default. Important files include:

- results.csv — training and validation history.
- results.png — loss and metric curves.
- confusion_matrix.png — class confusion visualization, when generated.
- weights/best.pt — best checkpoint.
- week2_summary.json — actual validation metrics and experiment settings.

Generated runs and model weights are ignored by Git to avoid large accidental commits. Copy the actual small logs/plots into training_logs if needed for submission.

## Dataset and metric caveat

COCO128 is a small public sample dataset used to verify the training pipeline. The report records the measured run #7 metrics from results.csv and week2_summary.json. These results do not establish production-level accuracy or generalization.

For object detection, report precision, recall, mAP@50, and mAP@50–95. Also inspect box/classification/DFL losses, per-class behavior, false positives, false negatives, and runtime on identified hardware.

## Current status

- [x] Week 1 algorithm and preprocessing strategy.
- [x] Image, video, and webcam inference scripts.
- [x] Week 2 YOLO11n training script.
- [x] Documented Week 2 notebook and report.
- [x] Complete a 30-epoch GitHub Actions training run and preserve genuine logs, plots, metrics, and checkpoints (run #7).
- [ ] Evaluate on a larger independent or target-domain dataset.
- [ ] Compare model sizes and augmentation settings.

## Week 3 — Real-time inference optimization

The original `src/video_detection.py` remains the baseline. The optimized path is in `src/optimized_video_detection.py` and supports a smaller input size (default 512), optional FP16 on compatible CUDA devices, frame stride, and a configurable maximum detections per frame.

Run optimized video inference:

    python -m src.optimized_video_detection --source path/to/video.mp4 --imgsz 512 --no-display

On a supported CUDA GPU, add `--half` to enable FP16. Do not expect FP16 acceleration on CPU or Apple MPS.

Compare inference settings on a fixed image folder:

    python -m src.benchmark_optimization --source data/benchmark_images --baseline-imgsz 640 --optimized-imgsz 512 --warmup 5 --repeats 3

The benchmark writes `training_logs/week3_benchmark.json` with mean/median/P95 latency, throughput, speedup, and prediction agreement. Prediction agreement is not ground-truth accuracy. Evaluate precision, recall, and mAP on a labelled validation set before claiming no accuracy loss.

See `docs/week3_optimization_report.md` and `training_logs/WEEK3_RESULTS_TEMPLATE.md` for the methodology and results record. Actual hardware measurements must be collected locally; none are fabricated in the report.

## Week 4 — Integrated visual inspection prototype

A small quality-inspection simulation is available through a REST API and Streamlit client. The API reuses YOLO11n for image and video inference.

Install the dependencies, then start the API:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the interface:

```bash
streamlit run app.py
```

Open `http://localhost:8501`. The API Swagger documentation is at `http://127.0.0.1:8000/docs`.

Run API unit tests (the detector is mocked; no weights or GPU are needed):

```bash
python -m pytest -q
```

GitHub Actions runs this API test suite on pushes to `main` and `week4-integration`, and on pull requests targeting `main`.

The automated API tests use a mocked detector and do not require model weights or a GPU. The original local Anaconda test run completed with **4 passed**. The GitHub Actions test workflow now runs all five API tests, including a mocked video-response test; the latest run passed **5 tests** on Python 3.11. The direct `pytest -q` command initially failed to resolve the `src` package, so use the module invocation from the repository root.

The local integration was also manually exercised for API startup, image inference, annotated image output, video inference and MP4 playback. Streamlit image upload was verified; Streamlit video playback, corrupt-video handling and webcam operation remain unverified. See [docs/week4_integration_report.md](docs/week4_integration_report.md) for architecture, API contracts, actual test outcomes and limitations.
