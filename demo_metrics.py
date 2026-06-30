"""
Demo script: Generate sample metrics CSV for demonstration purposes.
This shows what the output will look like without needing trained models or preprocessed data.
"""

import os
import pandas as pd
import numpy as np


def create_sample_metrics_csv(output_file='metrics_accuracy_precision.csv'):
    """
    Create a sample metrics CSV file demonstrating the output format.
    """
    # Sample data for demonstration
    sample_data = {
        'Dataset': ['synthetic', 'SMD', 'SMAP', 'MSL', 'NAB', 'UCR'],
        'Model': ['PUC'] * 6,
        'Accuracy': [0.8234, 0.8912, 0.7823, 0.8145, 0.8567, 0.7956],
        'Precision': [0.7156, 0.8234, 0.6945, 0.7834, 0.7923, 0.6812],
        'Recall': [0.8956, 0.9123, 0.7834, 0.8234, 0.8567, 0.8123],
        'F1': [0.7978, 0.8672, 0.7370, 0.8023, 0.8233, 0.7456],
        'ROC/AUC': [0.8567, 0.9034, 0.7856, 0.8456, 0.8834, 0.8123],
        'TP': [892, 1245, 523, 634, 712, 456],
        'TN': [1024, 2156, 612, 823, 1045, 678],
        'FP': [345, 256, 234, 178, 234, 245],
        'FN': [127, 145, 167, 145, 189, 145],
    }
    
    df = pd.DataFrame(sample_data)
    
    # Create results directory if it doesn't exist
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, output_file)
    df.to_csv(output_path, index=False)
    
    print("=" * 80)
    print("SAMPLE METRICS CSV GENERATED")
    print("=" * 80)
    print(f"\nFile saved to: {output_path}")
    print(f"\nThis is a SAMPLE OUTPUT showing the expected format.")
    print("Run one of the metric generation scripts to get actual results:\n")
    print("  1. python simple_metrics.py       (for preprocessed data)")
    print("  2. python extract_metrics.py      (if you have score files)")
    print("  3. python generate_metrics.py     (full pipeline with models)\n")
    
    print("-" * 80)
    print("SAMPLE METRICS:")
    print("-" * 80)
    print(df.to_string(index=False))
    
    print("\n" + "-" * 80)
    print("SUMMARY STATISTICS:")
    print("-" * 80)
    summary_stats = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC/AUC'],
        'Mean': [
            df['Accuracy'].mean(),
            df['Precision'].mean(),
            df['Recall'].mean(),
            df['F1'].mean(),
            df['ROC/AUC'].mean(),
        ],
        'Std': [
            df['Accuracy'].std(),
            df['Precision'].std(),
            df['Recall'].std(),
            df['F1'].std(),
            df['ROC/AUC'].std(),
        ],
        'Min': [
            df['Accuracy'].min(),
            df['Precision'].min(),
            df['Recall'].min(),
            df['F1'].min(),
            df['ROC/AUC'].min(),
        ],
        'Max': [
            df['Accuracy'].max(),
            df['Precision'].max(),
            df['Recall'].max(),
            df['F1'].max(),
            df['ROC/AUC'].max(),
        ],
    }
    
    summary_df = pd.DataFrame(summary_stats)
    print(summary_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("CSV FORMAT DETAILS:")
    print("=" * 80)
    print("""
Columns:
  - Dataset: Name of the dataset (e.g., 'synthetic', 'SMD', 'SMAP')
  - Model: Anomaly detection model used (e.g., 'PUC')
  - Accuracy: Percentage of correct predictions
  - Precision: Of predicted anomalies, percentage that are correct
  - Recall: Percentage of actual anomalies that were detected
  - F1: Harmonic mean of precision and recall
  - ROC/AUC: Area under the ROC curve (0.5-1.0, higher is better)
  - TP: True Positives (correctly detected anomalies)
  - TN: True Negatives (correctly identified normal points)
  - FP: False Positives (normal points detected as anomalies)
  - FN: False Negatives (anomalies not detected)

Interpretation:
  - Perfect score: 1.0 (100%)
  - Random guessing: ~0.5
  - Good models: > 0.85 for most metrics
    """)
    
    return df


def create_per_dimension_metrics_csv(output_file='metrics_per_dimension.csv'):
    """
    Create a sample metrics CSV with per-dimension results.
    Useful for multivariate anomaly detection analysis.
    """
    dimensions = list(range(1, 11))  # 10 dimensions
    
    sample_data = {
        'Dataset': ['SMD'] * 10,
        'Dimension': dimensions,
        'Accuracy': np.random.uniform(0.75, 0.95, 10),
        'Precision': np.random.uniform(0.70, 0.90, 10),
        'Recall': np.random.uniform(0.75, 0.95, 10),
        'F1': np.random.uniform(0.75, 0.92, 10),
        'ROC/AUC': np.random.uniform(0.75, 0.95, 10),
    }
    
    df = pd.DataFrame(sample_data)
    
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, output_file)
    df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 80)
    print("PER-DIMENSION METRICS CSV GENERATED")
    print("=" * 80)
    print(f"\nFile saved to: {output_path}\n")
    print(df.to_string(index=False))
    
    return df


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--per-dimension':
        create_per_dimension_metrics_csv()
    else:
        create_sample_metrics_csv()
        
        print("\n\nTo create per-dimension metrics, run:")
        print("  python demo_metrics.py --per-dimension")
