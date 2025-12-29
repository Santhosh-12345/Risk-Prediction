"""
Time-Series to Text Conversion Module.
Converts vital signs time-series data to natural language text descriptions using LLM.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoModelForCausalLM, AutoTokenizer
import config
from pathlib import Path


class TimeSeriesToTextConverter:
    """
    Converts time-series vital signs data to natural language text using LLM.
    Uses LLM-based generation as the primary method.
    """
    
    def __init__(self, model_name: Optional[str] = None, use_llm: bool = True, device: Optional[str] = None):
        """
        Initialize the time-series to text converter.
        
        Args:
            model_name: Name of the LLM model to use (default: GPT-2)
            use_llm: Whether to use LLM for text generation (default: True)
            device: Device to run model on ('cuda', 'cpu', or None for auto)
        """
        self.config = config
        self.use_llm = use_llm
        self.model_name = model_name or self.config.TS2TEXT_MODEL
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        if self.use_llm:
            print(f"Loading LLM model: {self.model_name}...")
            print(f"Using device: {self.device}")
            
            try:
                # Try to load as AutoModel (for newer models)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            except:
                # Fallback to GPT2
                self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
                self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
            
            # Set pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model.to(self.device)
            self.model.eval()
            print("LLM model loaded successfully")
        else:
            self.model = None
            self.tokenizer = None
            print("Using template-based text generation (LLM disabled)")
    
    def _vital_name_to_readable(self, vital_name: str) -> str:
        """Convert vital sign code to readable name."""
        mapping = {
            'HEART_RATE': 'heart rate',
            'SYSTOLIC_BP': 'systolic blood pressure',
            'DIASTOLIC_BP': 'diastolic blood pressure',
            'MEAN_BP': 'mean arterial pressure',
            'RESPIRATORY_RATE': 'respiratory rate',
            'TEMPERATURE': 'temperature',
            'SPO2': 'oxygen saturation (SpO2)',
            'GLUCOSE': 'blood glucose'
        }
        return mapping.get(vital_name, vital_name.lower().replace('_', ' '))
    
    def _get_vital_statistics(self, vital_series: pd.Series) -> Dict:
        """Calculate statistics for a vital sign time series."""
        if len(vital_series.dropna()) == 0:
            return {
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0,
                'trend': 'stable'
            }
        
        clean_series = vital_series.dropna()
        
        # Calculate basic statistics
        mean_val = float(clean_series.mean())
        std_val = float(clean_series.std()) if len(clean_series) > 1 else 0.0
        min_val = float(clean_series.min())
        max_val = float(clean_series.max())
        
        # Calculate trend (simple linear regression)
        if len(clean_series) >= 2:
            x = np.arange(len(clean_series))
            slope = np.polyfit(x, clean_series.values, 1)[0]
            if slope > 0.1:
                trend = 'increasing'
            elif slope < -0.1:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'stable'
        
        return {
            'mean': mean_val,
            'std': std_val,
            'min': min_val,
            'max': max_val,
            'trend': trend
        }
    
    def _generate_template_text(self, patient_vitals: pd.DataFrame) -> str:
        """
        Generate text description from vital signs using template-based approach.
        
        Args:
            patient_vitals: DataFrame with columns CHARTTIME and vital sign columns
            
        Returns:
            Text description of vital signs
        """
        vital_text_parts = []
        
        # Get all vital sign columns (exclude CHARTTIME)
        vital_cols = [col for col in patient_vitals.columns if col != 'CHARTTIME']
        
        if len(vital_cols) == 0:
            return "No vital signs data available."
        
        # Process each vital sign
        for vital_col in vital_cols:
            vital_series = patient_vitals[vital_col]
            stats = self._get_vital_statistics(vital_series)
            
            if stats['mean'] == 0 and stats['std'] == 0:
                continue  # Skip if no data
            
            vital_name = self._vital_name_to_readable(vital_col)
            
            # Generate description for this vital
            mean_val = stats['mean']
            std_val = stats['std']
            min_val = stats['min']
            max_val = stats['max']
            trend = stats['trend']
            
            # Format numbers appropriately
            if 'BP' in vital_col or 'PRESSURE' in vital_col:
                mean_str = f"{mean_val:.1f} mmHg"
                min_str = f"{min_val:.1f} mmHg"
                max_str = f"{max_val:.1f} mmHg"
            elif 'TEMPERATURE' in vital_col:
                mean_str = f"{mean_val:.1f}°F"
                min_str = f"{min_val:.1f}°F"
                max_str = f"{max_val:.1f}°F"
            elif 'SPO2' in vital_col:
                mean_str = f"{mean_val:.1f}%"
                min_str = f"{min_val:.1f}%"
                max_str = f"{max_val:.1f}%"
            elif 'GLUCOSE' in vital_col:
                mean_str = f"{mean_val:.1f} mg/dL"
                min_str = f"{min_val:.1f} mg/dL"
                max_str = f"{max_val:.1f} mg/dL"
            elif 'RATE' in vital_col:
                mean_str = f"{mean_val:.1f} bpm"
                min_str = f"{min_val:.1f} bpm"
                max_str = f"{max_val:.1f} bpm"
            else:
                mean_str = f"{mean_val:.2f}"
                min_str = f"{min_val:.2f}"
                max_str = f"{max_val:.2f}"
            
            # Create description
            trend_desc = f", {trend} trend" if trend != 'stable' else ""
            vital_desc = (
                f"{vital_name}: mean {mean_str} (range: {min_str} to {max_str}){trend_desc}. "
            )
            vital_text_parts.append(vital_desc)
        
        # Combine all descriptions
        full_text = "Vital signs over the monitoring period: " + " ".join(vital_text_parts)
        
        # Add temporal information if available
        if 'CHARTTIME' in patient_vitals.columns:
            time_span = patient_vitals['CHARTTIME'].max() - patient_vitals['CHARTTIME'].min()
            hours = time_span.total_seconds() / 3600
            if hours > 0:
                full_text += f" Data collected over {hours:.1f} hours."
        
        return full_text
    
    def _format_vitals_for_llm(self, patient_vitals: pd.DataFrame) -> str:
        """
        Format vital signs data into a structured prompt for LLM.
        
        Args:
            patient_vitals: DataFrame with CHARTTIME and vital sign columns
            
        Returns:
            Formatted string with vital signs data
        """
        vital_cols = [col for col in patient_vitals.columns if col != 'CHARTTIME']
        
        if len(vital_cols) == 0:
            return "No vital signs data available."
        
        # Build structured data string
        vital_data_lines = []
        
        for vital_col in vital_cols:
            vital_series = patient_vitals[vital_col].dropna()
            if len(vital_series) == 0:
                continue
            
            vital_name = self._vital_name_to_readable(vital_col)
            stats = self._get_vital_statistics(patient_vitals[vital_col])
            
            if stats['mean'] == 0 and stats['std'] == 0:
                continue
            
            # Format values with units
            if 'BP' in vital_col or 'PRESSURE' in vital_col:
                unit = 'mmHg'
            elif 'TEMPERATURE' in vital_col:
                unit = '°F'
            elif 'SPO2' in vital_col:
                unit = '%'
            elif 'GLUCOSE' in vital_col:
                unit = 'mg/dL'
            elif 'RATE' in vital_col:
                unit = 'bpm'
            else:
                unit = ''
            
            mean_val = stats['mean']
            min_val = stats['min']
            max_val = stats['max']
            trend = stats['trend']
            
            # Create data line
            data_line = f"{vital_name}: mean={mean_val:.1f}{unit}, min={min_val:.1f}{unit}, max={max_val:.1f}{unit}, trend={trend}"
            vital_data_lines.append(data_line)
        
        # Add temporal information
        time_info = ""
        if 'CHARTTIME' in patient_vitals.columns:
            time_span = patient_vitals['CHARTTIME'].max() - patient_vitals['CHARTTIME'].min()
            hours = time_span.total_seconds() / 3600
            if hours > 0:
                time_info = f"\nMonitoring period: {hours:.1f} hours"
        
        formatted_data = "\n".join(vital_data_lines) + time_info
        return formatted_data
    
    def _generate_with_llm(self, patient_vitals: pd.DataFrame) -> str:
        """
        Generate clinical text directly from vital signs using LLM.
        
        Args:
            patient_vitals: DataFrame with CHARTTIME and vital sign columns
            
        Returns:
            Generated clinical text
        """
        if not self.use_llm or self.model is None:
            return self._generate_template_text(patient_vitals)
        
        try:
            # Format vital signs data
            vital_data = self._format_vitals_for_llm(patient_vitals)
            
            # Create a well-structured prompt for clinical note generation
            prompt = f"""Convert the following patient vital signs monitoring data into a concise clinical note in natural language. Write as a healthcare professional would document in a patient chart.

Vital Signs Data:
{vital_data}

Clinical Note:"""
            
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors='pt',
                max_length=400,  # Leave room for generation
                truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs['input_ids'],
                    max_length=min(inputs['input_ids'].shape[1] + 150, self.config.MAX_VITAL_TEXT_LENGTH),
                    num_return_sequences=1,
                    temperature=0.8,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract the generated part (after the prompt)
            if "Clinical Note:" in generated_text:
                generated_text = generated_text.split("Clinical Note:")[-1].strip()
            elif prompt in generated_text:
                generated_text = generated_text.split(prompt)[-1].strip()
            
            # Clean up the text
            generated_text = generated_text.strip()
            
            # If generation failed or is too short, fallback to template
            if len(generated_text) < 20 or generated_text == "":
                return self._generate_template_text(patient_vitals)
            
            return generated_text
            
        except Exception as e:
            print(f"Error in LLM generation: {e}. Falling back to template text.")
            return self._generate_template_text(patient_vitals)
    
    def convert_patient_vitals(self, patient_vitals: pd.DataFrame) -> str:
        """
        Convert a patient's vital signs to text using LLM.
        
        Args:
            patient_vitals: DataFrame with CHARTTIME and vital sign columns
            
        Returns:
            Text description of vital signs
        """
        # Use LLM as primary method
        if self.use_llm and self.model is not None:
            return self._generate_with_llm(patient_vitals)
        else:
            # Fallback to template if LLM is disabled
            return self._generate_template_text(patient_vitals)
    
    def convert_batch(self, patient_vitals_dict: Dict[str, pd.DataFrame],
                     save_output: bool = True) -> Dict[str, str]:
        """
        Convert multiple patients' vital signs to text.
        
        Args:
            patient_vitals_dict: Dictionary mapping patient_id to their vital signs DataFrame
            save_output: Whether to save generated text to disk
            
        Returns:
            Dictionary mapping patient_id to generated text
        """
        print("=" * 60)
        print("Converting Time-Series Vital Signs to Text")
        print("=" * 60)
        
        patient_texts = {}
        
        for i, (patient_id, vitals_df) in enumerate(patient_vitals_dict.items()):
            if (i + 1) % 100 == 0:
                print(f"Processing patient {i+1}/{len(patient_vitals_dict)}...")
            
            try:
                text = self.convert_patient_vitals(vitals_df)
                patient_texts[patient_id] = text
            except Exception as e:
                print(f"Error processing patient {patient_id}: {e}")
                patient_texts[patient_id] = "Error generating text description."
        
        print(f"\nConverted {len(patient_texts)} patients' vitals to text")
        
        # Save output
        if save_output:
            Path(self.config.TEXT_DATA_DIR).mkdir(parents=True, exist_ok=True)
            output_path = Path(self.config.TEXT_DATA_DIR) / 'vital_texts.pkl'
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(patient_texts, f)
            print(f"Saved generated texts to {output_path}")
            
            # Also save as CSV
            csv_path = Path(self.config.TEXT_DATA_DIR) / 'vital_texts.csv'
            text_df = pd.DataFrame({
                'PATIENT_ID': list(patient_texts.keys()),
                'VITAL_TEXT': list(patient_texts.values())
            })
            text_df.to_csv(csv_path, index=False)
            print(f"Saved texts CSV to {csv_path}")
        
        print("=" * 60)
        print("Time-Series to Text Conversion Complete!")
        print("=" * 60)
        
        return patient_texts


def main():
    """Main function for testing."""
    import argparse
    import pickle
    
    parser = argparse.ArgumentParser(description='Convert vital signs time-series to text')
    parser.add_argument('--vitals_path', type=str, required=True,
                       help='Path to preprocessed patient_vitals.pkl file')
    parser.add_argument('--no_llm', action='store_true',
                       help='Disable LLM and use template-based generation')
    
    args = parser.parse_args()
    
    # Load patient vitals
    print(f"Loading patient vitals from {args.vitals_path}...")
    with open(args.vitals_path, 'rb') as f:
        patient_vitals = pickle.load(f)
    
    # Convert to text
    converter = TimeSeriesToTextConverter(use_llm=not args.no_llm)
    patient_texts = converter.convert_batch(patient_vitals)
    
    # Print sample
    print("\n" + "=" * 60)
    print("Sample Generated Text:")
    print("=" * 60)
    sample_patient = list(patient_texts.keys())[0]
    print(f"Patient ID: {sample_patient}")
    print(f"Text: {patient_texts[sample_patient]}")


if __name__ == '__main__':
    main()

