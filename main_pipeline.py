"""
Main Pipeline Script for Cross-Modal Attention Framework.
Integrates ETL, Time-Series to Text Conversion, and Text Encoding.
"""

import argparse
import sys
from pathlib import Path
import config

# Import pipeline components
from etl_vitals import VitalSignsETL
from ts2text_converter import TimeSeriesToTextConverter
from text_encoder import ClinicalTextEncoder


def run_full_pipeline(chartevents_path: str, 
                     use_llm_for_text: bool = True,
                     text_encoder_model: str = None,
                     nrows: int = None,
                     pooling: str = 'cls'):
    """
    Run the complete pipeline: ETL -> TS2Text -> Text Encoding.
    
    Args:
        chartevents_path: Path to CHARTEVENTS.csv file
        use_llm_for_text: Whether to use LLM for text generation
        text_encoder_model: Name of text encoder model (default: ClinicalBERT)
        nrows: Number of rows to process (for testing)
        pooling: Pooling strategy for text encoding
    """
    print("=" * 80)
    print("Cross-Modal Attention Framework - Full Pipeline")
    print("=" * 80)
    print("\nPipeline Stages:")
    print("1. ETL: Extract and preprocess vital signs from CHARTEVENTS")
    print("2. TS2Text: Convert time-series vitals to natural language text")
    print("3. Text Encoding: Encode texts using ClinicalBERT/BioBERT")
    print("=" * 80 + "\n")
    
    # Stage 1: ETL
    print("\n" + "=" * 80)
    print("STAGE 1: ETL - Vital Signs Preprocessing")
    print("=" * 80 + "\n")
    
    etl = VitalSignsETL(chartevents_path)
    patient_vitals = etl.run_etl(nrows=nrows, save_output=True)
    
    if len(patient_vitals) == 0:
        print("ERROR: No patient data extracted. Please check your CHARTEVENTS file.")
        return
    
    print(f"\n✓ ETL Complete: Processed {len(patient_vitals)} patients\n")
    
    # Stage 2: Time-Series to Text Conversion
    print("\n" + "=" * 80)
    print("STAGE 2: Time-Series to Text Conversion")
    print("=" * 80 + "\n")
    
    ts2text = TimeSeriesToTextConverter(use_llm=use_llm_for_text)
    patient_texts = ts2text.convert_batch(patient_vitals, save_output=True)
    
    print(f"\n✓ TS2Text Complete: Generated text for {len(patient_texts)} patients\n")
    
    # Stage 3: Text Encoding
    print("\n" + "=" * 80)
    print("STAGE 3: Text Encoding with ClinicalBERT")
    print("=" * 80 + "\n")
    
    text_encoder = ClinicalTextEncoder(model_name=text_encoder_model)
    patient_embeddings = text_encoder.encode_patient_texts(
        patient_texts, 
        pooling=pooling, 
        save_output=True
    )
    
    print(f"\n✓ Text Encoding Complete: Encoded {len(patient_embeddings)} patients\n")
    
    # Summary
    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)
    print(f"✓ Patients processed: {len(patient_vitals)}")
    print(f"✓ Texts generated: {len(patient_texts)}")
    print(f"✓ Embeddings created: {len(patient_embeddings)}")
    print(f"✓ Embedding dimension: {list(patient_embeddings.values())[0].shape[0]}")
    print("\nOutput files:")
    print(f"  - Preprocessed vitals: {config.PREPROCESSED_DATA_DIR}/patient_vitals.pkl")
    print(f"  - Generated texts: {config.TEXT_DATA_DIR}/vital_texts.pkl")
    print(f"  - Text embeddings: {config.EMBEDDINGS_DIR}/text_embeddings.pkl")
    print("=" * 80 + "\n")
    
    # Print sample
    print("\n" + "=" * 80)
    print("SAMPLE OUTPUT")
    print("=" * 80)
    sample_patient = list(patient_texts.keys())[0]
    print(f"\nPatient ID: {sample_patient}")
    print(f"\nGenerated Text:\n{patient_texts[sample_patient][:500]}...")
    print(f"\nEmbedding Shape: {patient_embeddings[sample_patient].shape}")
    print("=" * 80 + "\n")


def run_from_preprocessed(vitals_path: str,
                         use_llm_for_text: bool = True,
                         text_encoder_model: str = None,
                         pooling: str = 'cls'):
    """
    Run pipeline starting from preprocessed vitals (skip ETL).
    
    Args:
        vitals_path: Path to preprocessed patient_vitals.pkl file
        use_llm_for_text: Whether to use LLM for text generation
        text_encoder_model: Name of text encoder model
        pooling: Pooling strategy for text encoding
    """
    import pickle
    
    print("=" * 80)
    print("Running Pipeline from Preprocessed Vitals")
    print("=" * 80 + "\n")
    
    # Load preprocessed vitals
    print(f"Loading preprocessed vitals from {vitals_path}...")
    with open(vitals_path, 'rb') as f:
        patient_vitals = pickle.load(f)
    
    print(f"Loaded {len(patient_vitals)} patients\n")
    
    # Stage 2: TS2Text
    print("=" * 80)
    print("STAGE 2: Time-Series to Text Conversion")
    print("=" * 80 + "\n")
    
    ts2text = TimeSeriesToTextConverter(use_llm=use_llm_for_text)
    patient_texts = ts2text.convert_batch(patient_vitals, save_output=True)
    
    # Stage 3: Text Encoding
    print("\n" + "=" * 80)
    print("STAGE 3: Text Encoding")
    print("=" * 80 + "\n")
    
    text_encoder = ClinicalTextEncoder(model_name=text_encoder_model)
    patient_embeddings = text_encoder.encode_patient_texts(
        patient_texts,
        pooling=pooling,
        save_output=True
    )
    
    print(f"\n✓ Pipeline Complete!")
    print(f"✓ Texts: {len(patient_texts)}, Embeddings: {len(patient_embeddings)}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Cross-Modal Attention Framework - Main Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline from CHARTEVENTS.csv
  python main_pipeline.py --chartevents_path data/CHARTEVENTS.csv
  
  # Run with LLM for text generation
  python main_pipeline.py --chartevents_path data/CHARTEVENTS.csv --use_llm
  
  # Run from preprocessed vitals
  python main_pipeline.py --vitals_path data/preprocessed/patient_vitals.pkl
  
  # Test with limited rows
  python main_pipeline.py --chartevents_path data/CHARTEVENTS.csv --nrows 10000
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--chartevents_path', type=str,
                            help='Path to CHARTEVENTS.csv file (run full pipeline)')
    input_group.add_argument('--vitals_path', type=str,
                            help='Path to preprocessed patient_vitals.pkl (skip ETL)')
    
    # Options
    parser.add_argument('--no_llm', action='store_true',
                       help='Disable LLM and use template-based text generation (default: LLM enabled)')
    parser.add_argument('--text_encoder_model', type=str, default=None,
                       help='Text encoder model name (default: ClinicalBERT)')
    parser.add_argument('--nrows', type=int, default=None,
                       help='Number of rows to process from CHARTEVENTS (for testing)')
    parser.add_argument('--pooling', type=str, default='cls',
                       choices=['cls', 'mean', 'max', 'last'],
                       help='Pooling strategy for text encoding (default: cls)')
    
    args = parser.parse_args()
    
    # Run pipeline
    if args.chartevents_path:
        run_full_pipeline(
            chartevents_path=args.chartevents_path,
            use_llm_for_text=not args.no_llm,
            text_encoder_model=args.text_encoder_model,
            nrows=args.nrows,
            pooling=args.pooling
        )
    elif args.vitals_path:
        run_from_preprocessed(
            vitals_path=args.vitals_path,
            use_llm_for_text=not args.no_llm,
            text_encoder_model=args.text_encoder_model,
            pooling=args.pooling
        )


if __name__ == '__main__':
    main()

