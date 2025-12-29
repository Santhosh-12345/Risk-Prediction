"""
Example usage script demonstrating how to use individual components.
"""

import pickle
from pathlib import Path

# Example 1: Run ETL only
def example_etl():
    """Example: Extract and preprocess vital signs."""
    from etl_vitals import VitalSignsETL
    
    # Initialize ETL processor
    etl = VitalSignsETL(chartevents_path='path/to/CHARTEVENTS.csv')
    
    # Run ETL (use nrows for testing with smaller dataset)
    patient_vitals = etl.run_etl(nrows=10000, save_output=True)
    
    print(f"Processed {len(patient_vitals)} patients")
    
    # Access a specific patient's data
    if patient_vitals:
        sample_patient = list(patient_vitals.keys())[0]
        print(f"\nSample patient {sample_patient} data:")
        print(patient_vitals[sample_patient].head())


# Example 2: Convert vitals to text
def example_ts2text():
    """Example: Convert time-series vitals to text."""
    from ts2text_converter import TimeSeriesToTextConverter
    
    # Load preprocessed vitals
    with open('data/preprocessed/patient_vitals.pkl', 'rb') as f:
        patient_vitals = pickle.load(f)
    
    # Initialize converter (template-based)
    converter = TimeSeriesToTextConverter(use_llm=False)
    
    # Convert vitals to text
    patient_texts = converter.convert_batch(patient_vitals, save_output=True)
    
    # Print sample
    sample_patient = list(patient_texts.keys())[0]
    print(f"\nSample text for patient {sample_patient}:")
    print(patient_texts[sample_patient])


# Example 3: Encode texts
def example_text_encoding():
    """Example: Encode clinical texts."""
    from text_encoder import ClinicalTextEncoder
    
    # Load generated texts
    with open('data/text_generated/vital_texts.pkl', 'rb') as f:
        patient_texts = pickle.load(f)
    
    # Initialize encoder
    encoder = ClinicalTextEncoder()
    
    # Encode texts
    patient_embeddings = encoder.encode_patient_texts(
        patient_texts,
        pooling='cls',
        save_output=True
    )
    
    # Print sample
    sample_patient = list(patient_embeddings.keys())[0]
    print(f"\nSample embedding for patient {sample_patient}:")
    print(f"Shape: {patient_embeddings[sample_patient].shape}")
    print(f"First 10 values: {patient_embeddings[sample_patient][:10]}")


# Example 4: Single patient processing
def example_single_patient():
    """Example: Process a single patient through the pipeline."""
    import pandas as pd
    from ts2text_converter import TimeSeriesToTextConverter
    from text_encoder import ClinicalTextEncoder
    
    # Load preprocessed vitals
    with open('data/preprocessed/patient_vitals.pkl', 'rb') as f:
        patient_vitals = pickle.load(f)
    
    # Get a single patient
    patient_id = list(patient_vitals.keys())[0]
    patient_vital_df = patient_vitals[patient_id]
    
    print(f"Processing patient {patient_id}...")
    
    # Step 1: Convert to text
    converter = TimeSeriesToTextConverter(use_llm=False)
    text = converter.convert_patient_vitals(patient_vital_df)
    print(f"\nGenerated text:\n{text}")
    
    # Step 2: Encode text
    encoder = ClinicalTextEncoder()
    embedding = encoder.encode_text(text, pooling='cls')
    print(f"\nEmbedding shape: {embedding.shape}")
    print(f"Embedding (first 10): {embedding[:10]}")


if __name__ == '__main__':
    print("Example usage functions available:")
    print("1. example_etl() - Run ETL pipeline")
    print("2. example_ts2text() - Convert vitals to text")
    print("3. example_text_encoding() - Encode texts")
    print("4. example_single_patient() - Process single patient")
    print("\nUncomment and run the desired example function.")

