### Final project

Image classification on the Caltech-101 dataset using a classic Bag-of-Features pipeline.

## Structure

- `final.ipynb` — presents the final results for each section (for grade `3.0`, `4.0`, `5.0` ) .
- `train.py` — training script that builds the vocabulary, encodes images, trains the SVM, and saves the model to disk.
- `src/` — code for whole pipeline; notably `sift.py` (SIFT keypoint extraction, with both OpenCV and a custom implementation) and `bof.py` (Bag-of-Features encoding via k-means visual vocabulary).
- `data` - place for calltech dataset, personal dataset with five images for sift testing is already there under `data/falcon`
## Running
If one wants to reproduce results presented in `final.ipynb` follow these steps:

1. **Install uv** (if not already installed):
   ```bash
   curl -Lsf https://astral.sh/uv/install.sh | sh
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Download the dataset** and place it at `data/caltech-101/101_ObjectCategories/`:
   ```
   https://data.caltech.edu/records/mzrjq-6wc02
   ```

4. **Train both pipeline from final.ipynb:**
   ```bash
   uv run python train.py --out models/svm_opencv.joblib
   uv run python train.py --no-opencv --out models/svm_personal.joblib

The trained model is saved to `models/` by default.
