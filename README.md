# TunSL Sign Image Recognition

Train and run two Tunisian Sign Language image classifiers: ResNet50 transfer learning and MediaPipe hand landmarks with XGBoost. This repository supports static images; it does not recognize motion or continuous signing.

## Dataset

The included corpus is attributed in its source README to Chakroun and Jerbi, “(First ever) Tunisian Sign Language Dataset,” Mendeley Data V1, DOI [10.17632/fbjjgzgv7f.1](https://doi.org/10.17632/fbjjgzgv7f.1). See [`dataset/LICENSE`](dataset/LICENSE) for the license present in this checkout (CC0 1.0); keep that notice with redistributed data. The original project README previously named CC BY 4.0, which conflicts with the included license. Verify the dataset source terms before redistribution.

Current usable local scan: 4,367 readable images across 56 sign labels. Counts are imbalanced (15–224 per class). The 56 images in `Transport/train` have generic filenames and no class subfolder, so they are excluded rather than assigned an invented label. The included dataset does not provide a complete train/validation split, so training uses a deterministic stratified 85/15 split.

Supported structures:

```text
dataset/Data/<class>/<image>.jpg
dataset/Data/<category>/<class>/<image>.jpg
dataset/Data/<category>/<class>/train/<image>.jpg
dataset/Data/<category>/<class>/validation/<image>.jpg
```

Images are discovered recursively. The image’s parent folder supplies its class, except known top-level domains with a direct split folder (such as `Transport/train`). Add classes by adding image folders. Bad images are reported by inspection and skipped by MediaPipe extraction.

## Requirements and setup

Python 3.14 x64 on Windows is the project target. TensorFlow and MediaPipe are CPU-capable; ResNet training benefits from a supported NVIDIA GPU, but GPU availability depends on the installed TensorFlow build and drivers. Training a full ResNet on CPU may take a long time.

PowerShell from the repository root:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

PowerShell may block activation on some machines. Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell session, then activate again. You can also invoke `.venv\Scripts\python.exe` directly.

The current workspace has Python 3.14.3 and a working `.venv`. Exact package versions are pinned in [`requirements.txt`](requirements.txt), based on that environment. TensorFlow is currently a release candidate, so recreate the environment and run `pip check` after dependency changes.

## Inspect and validate

```powershell
python scripts/inspect_dataset.py --data dataset/Data
```

Writes `outputs/metrics/dataset_report.json`, including class counts, split directories, corrupt-image count and a stable label mapping. Use `--data PATH` for a different dataset root.

## Train

ResNet50, with ImageNet weights by default:

```powershell
python scripts/train_resnet.py --data dataset/Data --epochs 15 --batch-size 16
```

Smoke run using a small sample from each class, one epoch, and random initialization (no download required):

```powershell
python scripts/train_resnet.py --limit-per-class 4 --epochs 1 --batch-size 8 --no-pretrained
```

MediaPipe + XGBoost requires the official MediaPipe task asset at `models/hand_landmarker.task` (or pass `--landmarker PATH`). This binary is not included. Download the Hand Landmarker model from the [official MediaPipe documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and place it at that path.

```powershell
python scripts/train_hybrid.py --data dataset/Data --landmarker models/hand_landmarker.task
```

`--limit-per-class N` gives a smoke run. MediaPipe extraction processes images one by one and can take time. Signs with no detected hand are represented by a fixed all-zero feature vector; unreadable images are skipped.

## Kaggle and Google Colab

The Windows environment remains defined by [`requirements.txt`](requirements.txt). Cloud notebooks should use the runtime's existing Linux TensorFlow/CUDA stack. [`requirements-cloud.txt`](requirements-cloud.txt) deliberately omits TensorFlow, CUDA and cuDNN pins, so it will not replace a working Kaggle/Colab TensorFlow install.

Do not force Python 3.14 in a cloud runtime. Use the Python version supplied by Kaggle or Colab and verify that its preinstalled TensorFlow build imports successfully; the supported Python/TensorFlow/CUDA matrix belongs to that runtime image.

Verify the runtime before installing anything:

```python
import sys, tensorflow as tf
print(sys.version)
print(tf.__version__)
print(tf.config.list_physical_devices("GPU"))
```

Install only helper packages that are missing, then download the reproducible MediaPipe asset:

```bash
%pip install -q -r requirements-cloud.txt
python scripts/setup_cloud.py --output /kaggle/working/hand_landmarker.task
```

Kaggle input is read-only, so keep outputs and caches under `/kaggle/working`:

```bash
export TUNSL_DATA_DIR=/kaggle/input/<dataset-name>/Data
export TUNSL_OUTPUT_DIR=/kaggle/working/outputs
export TUNSL_CACHE_DIR=/kaggle/working/cache
export TUNSL_LANDMARKER=/kaggle/working/hand_landmarker.task
python scripts/inspect_dataset.py --data "$TUNSL_DATA_DIR" --output "$TUNSL_OUTPUT_DIR/metrics/dataset_report.json"
python scripts/train_resnet.py --data "$TUNSL_DATA_DIR" --output "$TUNSL_OUTPUT_DIR" --cache-dir "$TUNSL_CACHE_DIR" --epochs 1 --limit-per-class 2 --no-pretrained
```

In Colab, mount Drive and point `TUNSL_DATA_DIR`, `TUNSL_OUTPUT_DIR`, `TUNSL_CACHE_DIR` and `TUNSL_LANDMARKER` to writable `/content` or `/content/drive/MyDrive/...` paths. The same non-interactive CLI commands work there. `--resume` reuses the latest ResNet checkpoint/backup or hybrid checkpoint; MediaPipe features are cached under `--cache-dir`.

The notebook template [`notebooks/cloud_smoke_test.ipynb`](notebooks/cloud_smoke_test.ipynb) verifies the runtime, inspects the configured dataset, constructs both models, runs short training tests and evaluates them. A non-empty GPU list plus a completed training run in the target runtime is required before claiming GPU support; this repository does not claim that without such a run.

### Unified dataset sources

All dataset-aware scripts accept the same source options. Local remains the default:

```bash
python scripts/inspect_dataset.py --source local --dataset-path C:\data\TunSL\Data
python scripts/train_resnet.py --source local --dataset-path C:\data\TunSL\Data --output outputs
```

Kaggle retrieval uses optional `kagglehub`, caches under `outputs/cache/datasets/kaggle`, and reuses KaggleHub's cache/output directory. In Kaggle Notebooks public resources are normally already authenticated; locally or in Colab configure KaggleHub authentication without committing credentials. Then run:

```bash
pip install -r requirements-datasets.txt
python scripts/inspect_dataset.py --source kaggle --dataset-id username/dataset-name
python scripts/train_resnet.py --source kaggle --dataset-id username/dataset-name --output outputs --epochs 1 --limit-per-class 2 --no-pretrained
```

GitHub retrieval downloads a public repository ZIP, safely extracts it, caches it under `outputs/cache/datasets/github`, and reuses an existing cached archive. It supports repository URLs and direct ZIP URLs; Git LFS pointer files and private/rate-limited repositories still require manual handling:

```bash
python scripts/inspect_dataset.py --source github --dataset-url https://github.com/username/dataset
python scripts/train_hybrid.py --source github --dataset-url https://github.com/username/dataset --landmarker models/hand_landmarker.task --limit-per-class 2 --estimators 5
```

Jupyter can call the same functions without shell arguments:

```python
from src.dataset_sources import resolve_dataset
from src.data_preprocessing import load_dataset_from_directory
root = resolve_dataset("local", dataset_path="/data/tunsl")
df, word_to_label, label_to_word = load_dataset_from_directory(root)
```

## Evaluate and predict

```powershell
python scripts/evaluate.py --model resnet --data dataset/Data
python scripts/predict.py --model resnet --image path\to\sign.jpg

python scripts/evaluate.py --model hybrid --data dataset/Data --landmarker models/hand_landmarker.task
python scripts/predict.py --model hybrid --image path\to\sign.jpg --landmarker models/hand_landmarker.task
```

Prediction returns the class, confidence score, and ranked alternatives. Scores are model probabilities and are not calibrated confidence estimates. Use the same dataset class mapping used for training.

## Architecture and artifacts

```text
src/data_preprocessing.py  recursive discovery, split logic, image input pipeline
src/resnet_model.py        ResNet50 architecture, callbacks, persistence, inference
src/hybrid_model.py        MediaPipe features and XGBoost persistence/inference
src/utils.py               evaluation metrics and JSON artifact helpers
scripts/                   inspection, training, evaluation, prediction CLIs
dataset/                   included images, source paper and license
outputs/checkpoints/       trained model files and label metadata (generated)
outputs/metrics/           evaluation JSON and training history (generated)
```

ResNet uses a frozen ImageNet ResNet50 backbone and a small classification head. Hybrid features contain 128 values: two hand slots, each with handedness score and 21 world-space XYZ landmarks. Hand slots are ordered by detected handedness where available. Both models save label mappings beside checkpoints.

Evaluation JSON includes accuracy, macro precision/recall/F1, per-class classification report and confusion matrix. ResNet output also contains epoch history. Checkpoints, maps, reports and downloaded task assets are ignored by Git.

## Reproducibility and limits

Label order is sorted by folder name; split seed is 42. Keep each checkpoint with its `labels.json`, hybrid metadata, and environment requirements. The dataset may contain related captures across splits; the random image split is not signer-independent and may overstate generalization. There is no signer metadata in the local folder layout. Classes are imbalanced, and the static image models do not capture temporal motion. MediaPipe can miss hands or fail on unusual orientations. Further work should add signer-separated data, class balancing, calibrated scores and video sequence recognition.

## Troubleshooting

- **Python version mismatch:** activate `.venv` and confirm `python --version` reports 3.14.x.
- **Dependency conflict:** run `python -m pip check`; recreate the venv if packages were mixed across interpreters.
- **TensorFlow install/import issue:** use Windows x64 Python 3.14 and pinned requirements. Check available memory; reduce batch size.
- **MediaPipe import or task error:** install from requirements and confirm the task asset exists at the path passed by `--landmarker`.
- **OpenCV cannot read an image:** use a supported image extension and inspect the file with `scripts/inspect_dataset.py`.
- **No dataset found:** pass the directory containing class/category folders with `--data`.
- **Wrong classes or empty class:** confirm images are under a class-named folder. Folder names define labels.
- **Missing checkpoint:** train the selected model first; artifacts are generated under `outputs/checkpoints/`.
- **Memory or slow CPU:** lower `--batch-size`, use `--limit-per-class` for smoke checks, or use a supported GPU environment.
- **PowerShell activation blocked:** use the process-scoped execution policy command above or invoke the venv Python executable directly.

## Attribution

The original README credits the repository contributors and dataset authors Chakroun and Jerbi. Dataset citation: Chakroun, Wassim; Jerbi, Rihab (2023), “(First ever) Tunisian Sign Language Dataset,” Mendeley Data V1, DOI [10.17632/fbjjgzgv7f.1](https://doi.org/10.17632/fbjjgzgv7f.1). The dataset license file in this checkout says CC0 1.0; verify upstream terms before redistribution.
