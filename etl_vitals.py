"""
ETL script for preprocessing CHARTEVENTS.csv from MIMIC-III dataset.
Extracts vital signs for specific time windows per patient.
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import os
from pathlib import Path
from typing import Dict, List, Tuple
import config

class VitalSignsETL:
    """
    Extract, Transform, and Load vital signs from MIMIC-III CHARTEVENTS.
    """
    
    def __init__(self, chartevents_path: str, config_obj=None):
        """
        Initialize ETL processor.
        
        Args:
            chartevents_path: Path to CHARTEVENTS.csv file
            config_obj: Configuration object (defaults to config module)
        """
        self.chartevents_path = chartevents_path
        self.config = config_obj or config
        self.vital_signs = self.config.VITAL_SIGNS
        self.time_window_hours = self.config.TIME_WINDOW_HOURS
        
        # Create output directories
        Path(self.config.PREPROCESSED_DATA_DIR).mkdir(parents=True, exist_ok=True)
        
    def load_data(self, nrows: int = None) -> pd.DataFrame:
        """
        Load CHARTEVENTS.csv file.
        
        Args:
            nrows: Number of rows to read (for testing, None = all rows)
            
        Returns:
            DataFrame with CHARTEVENTS data
        """
        print(f"Loading CHARTEVENTS from {self.chartevents_path}...")
        
        # MIMIC-III CHARTEVENTS columns: ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, 
        # ITEMID, CHARTTIME, STORETIME, CGID, VALUE, VALUENUM, VALUEUOM, WARNING, ERROR, RESULTSTATUS, STOPPED
        df = pd.read_csv(self.chartevents_path, nrows=nrows, low_memory=False)
        
        # Normalize column names to uppercase (handle both lowercase and uppercase)
        df.columns = df.columns.str.upper()
        
        print(f"Loaded {len(df)} rows from CHARTEVENTS")
        print(f"Columns: {list(df.columns)}")
        return df
    
    def filter_vital_signs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter CHARTEVENTS to only include vital signs of interest.
        
        Args:
            df: CHARTEVENTS DataFrame
            
        Returns:
            Filtered DataFrame with only vital signs
        """
        print("Filtering vital signs...")
        
        # Get all ITEMIDs for vital signs
        vital_itemids = []
        vital_mapping = {}
        for vital_name, itemids in self.vital_signs.items():
            for itemid in itemids:
                vital_itemids.append(itemid)
                vital_mapping[itemid] = vital_name
        
        # Filter to only vital signs
        vital_df = df[df['ITEMID'].isin(vital_itemids)].copy()
        
        # Map ITEMID to vital sign name
        vital_df['VITAL_TYPE'] = vital_df['ITEMID'].map(vital_mapping)
        
        print(f"Found {len(vital_df)} vital sign records")
        print(f"Vital signs distribution:\n{vital_df['VITAL_TYPE'].value_counts()}")
        
        return vital_df
    
    def convert_charttime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert CHARTTIME to datetime.
        
        Args:
            df: DataFrame with CHARTTIME column
            
        Returns:
            DataFrame with converted CHARTTIME
        """
        df = df.copy()
        df['CHARTTIME'] = pd.to_datetime(df['CHARTTIME'], errors='coerce')
        df = df.dropna(subset=['CHARTTIME'])
        return df
    
    def extract_time_window(self, df: pd.DataFrame, patient_id_col: str = 'SUBJECT_ID',
                           time_col: str = 'CHARTTIME') -> pd.DataFrame:
        """
        Extract last N hours of data for each patient.
        
        Args:
            df: DataFrame with patient data
            patient_id_col: Column name for patient ID
            time_col: Column name for time column
            
        Returns:
            DataFrame with data within time window
        """
        print(f"Extracting last {self.time_window_hours} hours of data per patient...")
        
        df = df.copy()
        df = df.sort_values([patient_id_col, time_col])
        
        # Group by patient and get the latest timestamp
        patient_groups = df.groupby(patient_id_col)
        
        windowed_data = []
        for patient_id, group in patient_groups:
            if len(group) == 0:
                continue
            
            # Get the latest timestamp for this patient
            latest_time = group[time_col].max()
            cutoff_time = latest_time - timedelta(hours=self.time_window_hours)
            
            # Filter to time window
            windowed_group = group[group[time_col] >= cutoff_time].copy()
            
            if len(windowed_group) > 0:
                windowed_data.append(windowed_group)
        
        if windowed_data:
            result_df = pd.concat(windowed_data, ignore_index=True)
            print(f"Extracted {len(result_df)} records within time window")
            return result_df
        else:
            print("No data found in time window")
            return pd.DataFrame()
    
    def pivot_vitals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot vital signs to have one row per patient-timestamp with columns for each vital.
        
        Args:
            df: DataFrame with vital signs
            
        Returns:
            Pivoted DataFrame
        """
        print("Pivoting vital signs...")
        
        # Use VALUENUM if available, otherwise try to convert VALUE to numeric
        df = df.copy()
        if 'VALUENUM' in df.columns:
            df['VALUE_NUMERIC'] = df['VALUENUM']
        else:
            df['VALUE_NUMERIC'] = pd.to_numeric(df['VALUE'], errors='coerce')
        
        # Remove rows with missing numeric values
        df = df.dropna(subset=['VALUE_NUMERIC'])
        
        # Group by patient, time, and vital type, taking mean if multiple values
        pivot_df = df.groupby(['SUBJECT_ID', 'CHARTTIME', 'VITAL_TYPE'])['VALUE_NUMERIC'].mean().reset_index()
        
        # Pivot to wide format
        pivot_df = pivot_df.pivot_table(
            index=['SUBJECT_ID', 'CHARTTIME'],
            columns='VITAL_TYPE',
            values='VALUE_NUMERIC',
            aggfunc='mean'
        ).reset_index()
        
        print(f"Created {len(pivot_df)} patient-timepoints")
        print(f"Vitals available: {list(pivot_df.columns[2:])}")
        
        return pivot_df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in vital signs.
        
        Args:
            df: DataFrame with vital signs
            
        Returns:
            DataFrame with imputed missing values
        """
        print(f"Handling missing values using {self.config.MISSING_VALUE_STRATEGY}...")
        
        df = df.copy()
        vital_cols = [col for col in df.columns if col not in ['SUBJECT_ID', 'CHARTTIME']]
        
        if self.config.MISSING_VALUE_STRATEGY == 'forward_fill':
            # Forward fill within each patient
            df[vital_cols] = df.groupby('SUBJECT_ID')[vital_cols].ffill()
            # Then backward fill
            df[vital_cols] = df.groupby('SUBJECT_ID')[vital_cols].bfill()
        elif self.config.MISSING_VALUE_STRATEGY == 'backward_fill':
            df[vital_cols] = df.groupby('SUBJECT_ID')[vital_cols].bfill()
            df[vital_cols] = df.groupby('SUBJECT_ID')[vital_cols].ffill()
        elif self.config.MISSING_VALUE_STRATEGY == 'interpolate':
            df[vital_cols] = df.groupby('SUBJECT_ID')[vital_cols].interpolate(method='linear')
        elif self.config.MISSING_VALUE_STRATEGY == 'mean':
            for col in vital_cols:
                df[col] = df[col].fillna(df[col].mean())
        
        # Fill remaining NaN with 0 (should be minimal after above steps)
        df[vital_cols] = df[vital_cols].fillna(0)
        
        missing_count = df[vital_cols].isna().sum().sum()
        print(f"Remaining missing values: {missing_count}")
        
        return df
    
    def normalize_vitals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize vital signs values.
        
        Args:
            df: DataFrame with vital signs
            
        Returns:
            DataFrame with normalized vital signs
        """
        print(f"Normalizing vitals using {self.config.NORMALIZATION_METHOD}...")
        
        df = df.copy()
        vital_cols = [col for col in df.columns if col not in ['SUBJECT_ID', 'CHARTTIME']]
        
        if self.config.NORMALIZATION_METHOD == 'standard':
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            df[vital_cols] = scaler.fit_transform(df[vital_cols])
        elif self.config.NORMALIZATION_METHOD == 'min_max':
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            df[vital_cols] = scaler.fit_transform(df[vital_cols])
        elif self.config.NORMALIZATION_METHOD == 'robust':
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
            df[vital_cols] = scaler.fit_transform(df[vital_cols])
        
        return df
    
    def process_patient_vitals(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Process vitals for each patient separately.
        
        Args:
            df: Pivoted DataFrame with vital signs
            
        Returns:
            Dictionary mapping patient_id to their vital signs DataFrame
        """
        print("Processing vitals per patient...")
        
        patient_vitals = {}
        for patient_id, group in df.groupby('SUBJECT_ID'):
            # Sort by time
            group = group.sort_values('CHARTTIME')
            # Remove patient ID column from the group
            group_data = group.drop('SUBJECT_ID', axis=1)
            patient_vitals[str(patient_id)] = group_data
        
        print(f"Processed vitals for {len(patient_vitals)} patients")
        return patient_vitals
    
    def run_etl(self, nrows: int = None, save_output: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Run the complete ETL pipeline.
        
        Args:
            nrows: Number of rows to process (for testing)
            save_output: Whether to save processed data to disk
            
        Returns:
            Dictionary mapping patient_id to their vital signs DataFrame
        """
        print("=" * 60)
        print("Starting ETL Pipeline for MIMIC-III CHARTEVENTS")
        print("=" * 60)
        
        # Load data
        df = self.load_data(nrows=nrows)
        
        # Filter to vital signs
        vital_df = self.filter_vital_signs(df)
        
        # Convert time column
        vital_df = self.convert_charttime(vital_df)
        
        # Extract time window
        vital_df = self.extract_time_window(vital_df)
        
        if len(vital_df) == 0:
            print("No data remaining after time window extraction")
            return {}
        
        # Pivot to wide format
        pivot_df = self.pivot_vitals(vital_df)
        
        # Handle missing values
        pivot_df = self.handle_missing_values(pivot_df)
        
        # Normalize (optional, can be skipped if you want raw values)
        # pivot_df = self.normalize_vitals(pivot_df)
        
        # Process per patient
        patient_vitals = self.process_patient_vitals(pivot_df)
        
        # Save output
        if save_output:
            output_path = os.path.join(self.config.PREPROCESSED_DATA_DIR, 'patient_vitals.pkl')
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(patient_vitals, f)
            print(f"\nSaved processed vitals to {output_path}")
            
            # Also save as CSV for inspection
            csv_path = os.path.join(self.config.PREPROCESSED_DATA_DIR, 'patient_vitals_all.csv')
            # Combine all patient data for CSV export
            all_data = []
            for patient_id, data in patient_vitals.items():
                data_copy = data.copy()
                data_copy['SUBJECT_ID'] = patient_id
                all_data.append(data_copy)
            if all_data:
                combined_df = pd.concat(all_data, ignore_index=True)
                combined_df.to_csv(csv_path, index=False)
                print(f"Saved combined CSV to {csv_path}")
        
        print("=" * 60)
        print("ETL Pipeline Complete!")
        print("=" * 60)
        
        return patient_vitals


def main():
    """Main function to run ETL."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ETL for MIMIC-III CHARTEVENTS')
    parser.add_argument('--chartevents_path', type=str, required=True,
                       help='Path to CHARTEVENTS.csv file')
    parser.add_argument('--nrows', type=int, default=None,
                       help='Number of rows to process (for testing)')
    
    args = parser.parse_args()
    
    # Run ETL
    etl = VitalSignsETL(args.chartevents_path)
    patient_vitals = etl.run_etl(nrows=args.nrows)
    
    print(f"\nProcessed {len(patient_vitals)} patients")


if __name__ == '__main__':
    main()

