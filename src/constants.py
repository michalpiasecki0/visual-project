from pathlib import Path

# --- Dataset ---
DATA_ROOT = Path("data/caltech-101/101_ObjectCategories")
DEFAULT_CLASSES = ["airplanes", "Motorbikes", "Faces", "butterfly"]

# --- SIFT ---
SIFT_N_OCTAVES = 4
SIFT_N_SCALES = 3           # intervals per octave (s)
SIFT_SIGMA_0 = 1.6          # initial blur
SIFT_ASSUMED_BLUR = 0.5     # assumed camera / pre-blur
SIFT_CONTRAST_THRESHOLD = 0.04
SIFT_EDGE_R = 10            # Hessian edge-ratio threshold
SIFT_MAX_ITER = 5           # Taylor refinement iterations

# --- Bag of Features ---
BOF_VOCAB_SIZE = 200

# --- SVM ---
SVM_KERNEL = "rbf"
SVM_C = 10.0
SVM_GAMMA = "scale"
