# Week 2 notebook

Open `week2_yolo_training.ipynb` and run the cells from top to bottom.

The notebook records:
- the Python, PyTorch, and accelerator environment;
- the YOLO11n + COCO128 experiment configuration;
- fine-tuning from pretrained weights;
- epoch-level training history and loss curves;
- final validation precision, recall, and mAP;
- a JSON summary and an error-analysis checklist.

The notebook is an executable experiment template. Its empty outputs are intentional until the user runs it. Do not treat unexecuted cells as evidence of training.

For a reproducible hosted run, use the **Week 2 YOLO11n training** workflow in the repository's Actions tab. It runs the training script on a GitHub-hosted CPU runner and uploads the generated CSV, plots, metrics summary, and checkpoints as a workflow artifact. The hosted-run hardware must be identified as GitHub Actions runner hardware, not as the user's MacBook.
