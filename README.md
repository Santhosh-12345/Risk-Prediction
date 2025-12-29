# Cross-Modal Attention Framework for Risk Prediction

This project implements a pipeline for processing MIMIC-III dataset vital signs data, converting time-series vitals to text, and encoding them using clinical language models.

## Architecture

For detailed architecture diagrams and system design, see [ARCHITECTURE.md](ARCHITECTURE.md).

### Quick Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    MIMIC-III CHARTEVENTS.csv                    │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 1: ETL Pipeline (etl_vitals.py)                         │
│  • Filter Vital Signs (HR, BP, SpO₂, RR, Temp, Glucose)        │
│  • Extract Last 24 Hours per Patient                           │
│  • Handle Missing Values & Normalize                            │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    patient_vitals.pkl
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 2: TS2Text Conversion (ts2text_converter.py)            │
│  • LLM-based: GPT-2 Text Generation                            │
│  • Fallback: Template-based Generation                         │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    vital_texts.pkl
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 3: Text Encoding (text_encoder.py)                       │
│  • ClinicalBERT/BioBERT Encoding                                │
│  • Pooling: CLS/Mean/Max/Last                                   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                  text_embeddings.pkl
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Downstream Applications                                        │
│  • Cross-Modal Attention Mechanisms                             │
│  • Risk Prediction Models                                       │
│  • Multi-Modal Fusion                                           │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
mimic_vitals_pipeline/
├── config.py              # Configuration parameters
├── etl_vitals.py          # ETL for CHARTEVENTS preprocessing
├── ts2text_converter.py   # Time-series to text conversion
├── text_encoder.py        # Text encoding with ClinicalBERT/BioBERT
├── main_pipeline.py       # Main pipeline integration script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Ensure you have access to MIMIC-III dataset (requires PhysioNet credentials).

## Usage

### Full Pipeline (ETL → TS2Text → Encoding)

Run the complete pipeline from CHARTEVENTS.csv:

```bash
python main_pipeline.py --chartevents_path path/to/CHARTEVENTS.csv
```

### Options

- `--no_llm`: Disable LLM and use template-based text generation (default: LLM enabled)
- `--text_encoder_model`: Specify text encoder model (default: ClinicalBERT)
- `--nrows`: Process only first N rows (for testing)
- `--pooling`: Pooling strategy for embeddings ('cls', 'mean', 'max', 'last')

### Examples

**Basic usage:**
```bash
python main_pipeline.py --chartevents_path CHARTEVENTS.csv
```

**Disable LLM (use template-based):**
```bash
python main_pipeline.py --chartevents_path CHARTEVENTS.csv --no_llm
```

**Test with limited data:**
```bash
python main_pipeline.py --chartevents_path CHARTEVENTS.csv --nrows 10000
```

**From preprocessed vitals (skip ETL):**
```bash
python main_pipeline.py --vitals_path data/preprocessed/patient_vitals.pkl
```

## Pipeline Stages

### 1. ETL (etl_vitals.py)

Extracts and preprocesses vital signs from CHARTEVENTS.csv:
- Filters to key vitals (HR, BP, SpO₂, RR, Temperature, Glucose)
- Extracts last 24 hours of data per patient
- Handles missing values
- Normalizes data (optional)
- Outputs: `data/preprocessed/patient_vitals.pkl`

### 2. Time-Series to Text (ts2text_converter.py)

Converts vital signs time-series to natural language text:
- **LLM-based generation (default)** - Uses GPT-2 or other language models
- Template-based fallback (if LLM disabled)
- Generates natural clinical-style descriptions
- Outputs: `data/text_generated/vital_texts.pkl`

### 3. Text Encoding (text_encoder.py)

Encodes generated texts using clinical language models:
- Uses ClinicalBERT/BioBERT
- Multiple pooling strategies (CLS, mean, max, last)
- Outputs: `data/embeddings/text_embeddings.pkl`

## Configuration

Edit `config.py` to customize:
- Vital signs to extract
- Time window size
- Missing value handling strategy
- Normalization method
- Model choices
- Output paths

## Output Files

The pipeline generates:

1. **Preprocessed Vitals**: `data/preprocessed/patient_vitals.pkl`
   - Dictionary mapping patient_id → DataFrame with vitals

2. **Generated Texts**: `data/text_generated/vital_texts.pkl`
   - Dictionary mapping patient_id → text description

3. **Text Embeddings**: `data/embeddings/text_embeddings.pkl`
   - Dictionary mapping patient_id → embedding vector

## Next Steps

The generated embeddings can be used for:
- Cross-modal attention mechanisms
- Risk prediction models
- Multi-modal fusion with clinical notes
- Downstream ML tasks

## Notes

- MIMIC-III dataset requires proper access credentials from PhysioNet
- CHARTEVENTS.csv can be very large - use `--nrows` for testing
- Text encoder models will be downloaded automatically on first use
- GPU recommended for text encoding large batches

