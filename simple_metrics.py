"""
Simple metrics generator - computes accuracy, precision, recall, F1, and ROC/AUC
from preprocessed test data and labels.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.pot import calc_point2point, adjust_predicts
from src.constants import *


def simple_metrics_from_binary_predictions(predictions, labels, dataset_name):
    """
    Calculate metrics from binary predictions and labels.
    
    Args:
        predictions: Binary predictions (0 or 1)
        labels: Binary ground truth labels (0 or 1)
        dataset_name: Name of the dataset
    
    Returns:
        Dictionary with metrics
    """
    if len(predictions.shape) > 1:
        predictions = np.mean(predictions, axis=1)
        predictions = (predictions > 0.5).astype(int)
    
    if len(labels.shape) > 1:
        labels = (np.sum(labels, axis=1) >= 1).astype(int)
    
    predictions = predictions.astype(int)
    labels = labels.astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    
    try:
        roc_auc = roc_auc_score(labels, predictions)
    except:
        roc_auc = 0
    
    # Calculate confusion matrix
    TP = np.sum((predictions == 1) & (labels == 1))
    TN = np.sum((predictions == 0) & (labels == 0))
    FP = np.sum((predictions == 1) & (labels == 0))
    FN = np.sum((predictions == 0) & (labels == 1))
    
    return {
        'Dataset': dataset_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'ROC/AUC': roc_auc,
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'Total_Samples': len(labels),
        'Anomalies': np.sum(labels),
        'Normal': len(labels) - np.sum(labels)
    }


def scan_output_folder_for_metrics(output_root=None):
    """
    Scan the output folder for preprocessed test/label files.
    """
    if output_root is None:
        output_root = output_folder  # Use from constants
    
    results = []
    
    if not os.path.exists(output_root):
        print(f"Output folder not found: {output_root}")
        print("Please ensure data has been preprocessed.")
        return None
    
    # Scan for dataset folders
    for dataset_dir in os.listdir(output_root):
        dataset_path = os.path.join(output_root, dataset_dir)
        if not os.path.isdir(dataset_path):
            continue
        
        try:
            # Look for test and labels files
            test_files = []
            label_files = []
            
            # Find all .npy files
            for file in os.listdir(dataset_path):
                if 'test' in file.lower() and file.endswith('.npy'):
                    test_files.append(os.path.join(dataset_path, file))
                if 'label' in file.lower() and file.endswith('.npy'):
                    label_files.append(os.path.join(dataset_path, file))
            
            # Match test and label files
            for test_file in test_files:
                for label_file in label_files:
                    try:
                        test_data = np.load(test_file)
                        labels = np.load(label_file)
                        
                        if len(test_data) == len(labels):
                            # Compute anomaly score as reconstruction error
                            if len(test_data.shape) > 1:
                                anomaly_scores = np.mean(test_data, axis=1)  # Simplified
                            else:
                                anomaly_scores = test_data
                            
                            # Generate predictions using threshold
                            threshold = np.percentile(anomaly_scores, 95)  # 95th percentile
                            predictions = (anomaly_scores > threshold).astype(int)
                            
                            metrics = simple_metrics_from_binary_predictions(
                                predictions, labels, dataset_dir
                            )
                            results.append(metrics)
                            print(f"✓ {dataset_dir}: Accuracy={metrics['Accuracy']:.4f}, "
                                  f"Precision={metrics['Precision']:.4f}, "
                                  f"F1={metrics['F1']:.4f}")
                            break
                    except Exception as e:
                        continue
        except Exception as e:
            print(f"Warning: Error processing {dataset_dir}: {e}")
            continue
    
    return results


def generate_simple_metrics_csv(output_file='metrics_accuracy_precision.csv'):
    """
    Generate metrics CSV from preprocessed data.
    """
    print("Scanning for preprocessed data...")
    print("-" * 80)
    
    results = scan_output_folder_for_metrics()
    
    if results:
        df = pd.DataFrame(results)
        
        # Reorder columns
        column_order = ['Dataset', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC/AUC', 
                        'TP', 'TN', 'FP', 'FN', 'Total_Samples', 'Anomalies', 'Normal']
        available_columns = [col for col in column_order if col in df.columns]
        df = df[available_columns + [col for col in df.columns if col not in available_columns]]
        
        # Save to CSV
        output_path = os.path.join('./results', output_file)
        os.makedirs('./results', exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print("\n" + "=" * 80)
        print(f"Metrics saved to: {output_path}")
        print("=" * 80)
        print("\nMetrics Summary:")
        summary_cols = ['Dataset', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC/AUC']
        print(df[summary_cols].to_string())
        
        print("\n" + "-" * 80)
        print("Average Metrics Across Datasets:")
        for col in ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC/AUC']:
            if col in df.columns:
                avg = df[col].mean()
                print(f"{col}: {avg:.4f}")
        
        return df
    else:
        print("\nNo preprocessed data found!")
        print("Please run preprocessing first or use generate_metrics.py with models.")
        return None


if __name__ == '__main__':
    df_results = generate_simple_metrics_csv('metrics_accuracy_precision.csv')
