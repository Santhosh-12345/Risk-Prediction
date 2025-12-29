"""
Configuration file for MIMIC-III vital signs preprocessing and cross-modal attention framework.
"""

# Vital Signs Item IDs (MIMIC-III D_ITEMS mapping)
# These are common ITEMIDs for vital signs in CHARTEVENTS
VITAL_SIGNS = {
    'HEART_RATE': [211, 220050],  # Heart Rate
    'SYSTOLIC_BP': [51, 442, 455, 6701, 220179, 220050],  # Systolic BP
    'DIASTOLIC_BP': [8368, 8440, 8441, 8555, 220180, 220051],  # Diastolic BP
    'MEAN_BP': [456, 52, 6702, 443, 220052, 220181, 225312],  # Mean Arterial Pressure
    'RESPIRATORY_RATE': [614, 615, 618, 219, 220, 224690, 224689],  # Respiratory Rate
    'TEMPERATURE': [223761, 223762, 676, 677, 678, 679],  # Temperature (Fahrenheit)
    'SPO2': [646, 220277, 834],  # SpO2
    'GLUCOSE': [807, 811, 1529, 3745, 3744, 225664, 220621, 226537],  # Blood Glucose
}

# Time window configuration
TIME_WINDOW_HOURS = 24  # Extract last 24 hours of data

# Preprocessing parameters
MISSING_VALUE_STRATEGY = 'forward_fill'  # Options: 'forward_fill', 'backward_fill', 'interpolate', 'mean'
NORMALIZATION_METHOD = 'standard'  # Options: 'standard', 'min_max', 'robust'

# Text generation parameters
TS2TEXT_MODEL = 'gpt2'  # LLM model for text generation (options: 'gpt2', 'gpt2-medium', 'distilgpt2', etc.)
MAX_VITAL_TEXT_LENGTH = 512
USE_LLM_BY_DEFAULT = True  # Use LLM as primary method (set False for template-based)

# Text encoding parameters
TEXT_ENCODER_MODEL = 'emilyalsentzer/Bio_ClinicalBERT'  # ClinicalBERT model
MAX_SEQUENCE_LENGTH = 512
BATCH_SIZE = 16

# Output paths
OUTPUT_DIR = './output'
PREPROCESSED_DATA_DIR = './data/preprocessed'
TEXT_DATA_DIR = './data/text_generated'
EMBEDDINGS_DIR = './data/embeddings'

