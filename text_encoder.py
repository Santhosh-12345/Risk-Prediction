"""
Text Encoding Module for Clinical Text.
Encodes clinical text (generated from vitals and clinical notes) using ClinicalBERT/BioBERT.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import Dict, List, Optional, Union
from pathlib import Path
import pickle
import pandas as pd
from tqdm import tqdm
import config


class ClinicalTextEncoder:
    """
    Encodes clinical text using pre-trained clinical language models.
    """
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the text encoder.
        
        Args:
            model_name: Name of the pre-trained model (default: ClinicalBERT)
            device: Device to run model on ('cuda', 'cpu', or None for auto)
        """
        self.config = config
        self.model_name = model_name or self.config.TEXT_ENCODER_MODEL
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Loading text encoder model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
        print("Text encoder model loaded successfully")
    
    def encode_text(self, text: str, pooling: str = 'cls') -> np.ndarray:
        """
        Encode a single text into an embedding vector.
        
        Args:
            text: Input text to encode
            pooling: Pooling strategy ('cls', 'mean', 'max', 'last')
            
        Returns:
            Embedding vector as numpy array
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=self.config.MAX_SEQUENCE_LENGTH,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encode
        with torch.no_grad():
            outputs = self.model(**inputs)
            hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]
        
        # Pooling
        if pooling == 'cls':
            # Use [CLS] token embedding
            embedding = hidden_states[0, 0, :].cpu().numpy()
        elif pooling == 'mean':
            # Mean pooling (excluding padding tokens)
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            masked_hidden = hidden_states * attention_mask
            sum_hidden = masked_hidden.sum(dim=1)
            sum_mask = attention_mask.sum(dim=1)
            embedding = (sum_hidden / sum_mask).squeeze().cpu().numpy()
        elif pooling == 'max':
            # Max pooling
            embedding = hidden_states.max(dim=1)[0].squeeze().cpu().numpy()
        elif pooling == 'last':
            # Last token embedding
            embedding = hidden_states[0, -1, :].cpu().numpy()
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
        
        return embedding
    
    def encode_batch(self, texts: List[str], batch_size: int = None,
                    pooling: str = 'cls', show_progress: bool = True) -> np.ndarray:
        """
        Encode a batch of texts into embedding vectors.
        
        Args:
            texts: List of texts to encode
            batch_size: Batch size for encoding
            pooling: Pooling strategy ('cls', 'mean', 'max', 'last')
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embedding vectors [n_texts, embedding_dim]
        """
        batch_size = batch_size or self.config.BATCH_SIZE
        embeddings = []
        
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding texts")
        
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                max_length=self.config.MAX_SEQUENCE_LENGTH,
                truncation=True,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Encode batch
            with torch.no_grad():
                outputs = self.model(**inputs)
                hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]
            
            # Pooling
            if pooling == 'cls':
                batch_embeddings = hidden_states[:, 0, :].cpu().numpy()
            elif pooling == 'mean':
                attention_mask = inputs['attention_mask'].unsqueeze(-1)
                masked_hidden = hidden_states * attention_mask
                sum_hidden = masked_hidden.sum(dim=1)
                sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)
                batch_embeddings = (sum_hidden / sum_mask).cpu().numpy()
            elif pooling == 'max':
                batch_embeddings = hidden_states.max(dim=1)[0].cpu().numpy()
            elif pooling == 'last':
                batch_embeddings = hidden_states[:, -1, :].cpu().numpy()
            else:
                raise ValueError(f"Unknown pooling strategy: {pooling}")
            
            embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        all_embeddings = np.vstack(embeddings)
        return all_embeddings
    
    def encode_patient_texts(self, patient_texts: Dict[str, str], pooling: str = 'cls',
                            save_output: bool = True) -> Dict[str, np.ndarray]:
        """
        Encode texts for multiple patients.
        
        Args:
            patient_texts: Dictionary mapping patient_id to text
            pooling: Pooling strategy ('cls', 'mean', 'max', 'last')
            save_output: Whether to save embeddings to disk
            
        Returns:
            Dictionary mapping patient_id to embedding vector
        """
        print("=" * 60)
        print("Encoding Clinical Texts")
        print("=" * 60)
        
        patient_ids = list(patient_texts.keys())
        texts = [patient_texts[pid] for pid in patient_ids]
        
        # Encode all texts
        embeddings_array = self.encode_batch(texts, pooling=pooling)
        
        # Create dictionary mapping patient_id to embedding
        patient_embeddings = {
            patient_id: embeddings_array[i] 
            for i, patient_id in enumerate(patient_ids)
        }
        
        print(f"\nEncoded {len(patient_embeddings)} patient texts")
        print(f"Embedding dimension: {embeddings_array.shape[1]}")
        
        # Save output
        if save_output:
            Path(self.config.EMBEDDINGS_DIR).mkdir(parents=True, exist_ok=True)
            
            # Save as pickle
            pkl_path = Path(self.config.EMBEDDINGS_DIR) / 'text_embeddings.pkl'
            with open(pkl_path, 'wb') as f:
                pickle.dump(patient_embeddings, f)
            print(f"Saved embeddings to {pkl_path}")
            
            # Save as numpy array with patient IDs
            npz_path = Path(self.config.EMBEDDINGS_DIR) / 'text_embeddings.npz'
            np.savez(
                npz_path,
                patient_ids=np.array(patient_ids),
                embeddings=embeddings_array
            )
            print(f"Saved embeddings array to {npz_path}")
        
        print("=" * 60)
        print("Text Encoding Complete!")
        print("=" * 60)
        
        return patient_embeddings
    
    def encode_from_file(self, texts_file: str, pooling: str = 'cls',
                        save_output: bool = True) -> Dict[str, np.ndarray]:
        """
        Load texts from file and encode them.
        
        Args:
            texts_file: Path to pickle file containing patient_texts dictionary
            pooling: Pooling strategy
            save_output: Whether to save embeddings
            
        Returns:
            Dictionary mapping patient_id to embedding vector
        """
        print(f"Loading texts from {texts_file}...")
        with open(texts_file, 'rb') as f:
            patient_texts = pickle.load(f)
        
        return self.encode_patient_texts(patient_texts, pooling=pooling, save_output=save_output)


def main():
    """Main function for testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Encode clinical texts')
    parser.add_argument('--texts_path', type=str, required=True,
                       help='Path to patient_texts.pkl file')
    parser.add_argument('--model_name', type=str, default=None,
                       help='Name of the text encoder model')
    parser.add_argument('--pooling', type=str, default='cls',
                       choices=['cls', 'mean', 'max', 'last'],
                       help='Pooling strategy')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize encoder
    encoder = ClinicalTextEncoder(model_name=args.model_name, device=args.device)
    
    # Encode texts
    patient_embeddings = encoder.encode_from_file(args.texts_path, pooling=args.pooling)
    
    # Print sample
    print("\n" + "=" * 60)
    print("Sample Embedding:")
    print("=" * 60)
    sample_patient = list(patient_embeddings.keys())[0]
    print(f"Patient ID: {sample_patient}")
    print(f"Embedding shape: {patient_embeddings[sample_patient].shape}")
    print(f"Embedding (first 10 values): {patient_embeddings[sample_patient][:10]}")


if __name__ == '__main__':
    main()

