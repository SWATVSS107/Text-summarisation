MODEL_NAME = "google/flan-t5-large"
DATASET_NAME = "cnn_dailymail"
DATASET_VERSION = "3.0.0"

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

BATCH_SIZE = 1          # FLAN-T5-LARGE is heavy
GRADIENT_ACCUMULATION = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 1          # increase later
FP16 = True

OUTPUT_DIR = "models/flan_t5_cnn"
