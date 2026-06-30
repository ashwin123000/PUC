"""
Extract metrics from existing scores and labels.
This is useful if you already have anomaly scores computed.
"""

import os
import numpy as np
import pandas as pd
from src.pot import calc_point2point, adjust_predicts, bf_search, pot_eval


def extract_metrics_from_scores(scores, labels, dataset_name, use_pot=True):
    """
    Extract metrics from precomputed anomaly scores.
    
    Args:
        scores: numpy array of anomaly scores
        labels: numpy array of binary labels (0 or 1)
        dataset_name: name of the dataset
        use_pot: whether to use POT method for threshold optimization
    
    Returns:
        Dictionary with metrics
    """
    if len(scores.shape) > 1:
        # If multivariate, aggregate across dimensions
        scores = np.mean(scores, axis=1)
    
    if len(labels.shape) > 1:
        labels = (np.sum(labels, axis=1) >= 1).astype(int)
    
    if use_pot and len(scores) > 100:
        # Use POT for adaptive threshold
        try:
            # Assume first 30% is training data for threshold estimation
            train_size = max(100, int(len(scores) * 0.3))
            init_scores = scores[:train_size]
            test_scores = scores[train_size:]
            test_labels = labels[train_size:]
            
            result, _ = pot_eval(init_scores, test_scores, test_labels)
            result['method'] = 'POT'
        except:
            # Fall back to best threshold search
            result, threshold = bf_search(scores, labels, 0, 1, step_num=100, verbose=False)
            result = {
                'f1': result[0],
                'precision': result[1],
                'recall': result[2],
                'TP': int(result[3]),
                'TN': int(result[4]),
                'FP': int(result[5]),
                'FN': int(result[6]),
                'ROC/AUC': result[7] if len(result) > 7 else 0,
                'threshold': threshold,
                'method': 'BestThreshold'
            }
    else:
        # Find best threshold by searching
        result, threshold = bf_search(scores, labels, 0, 1, step_num=100, verbose=False)
        result = {
            'f1': result[0],
            'precision': result[1],
            'recall': result[2],
            'TP': int(result[3]),
            'TN': int(result[4]),
            'FP': int(result[5]),
            'FN': int(result[6]),
            'ROC/AUC': result[7] if len(result) > 7 else 0,
            'threshold': threshold,
            'method': 'BestThreshold'
        }
    
    result['dataset'] = dataset_name
    return result


def generate_metrics_from_npy_files(data_folder='./data', output_file='metrics_results.csv'):
    """
    Generate metrics from .npy files in the data folder.
    Looks for score/label files for each dataset.
    
    Args:
        data_folder: folder containing dataset subfolders
        output_file: output CSV filename
    """
    results = []
    
    # Try to load score.npy if it exists
    if os.path.exists('score.npy'):
        print("Found score.npy - loading scores...")
        scores = np.load('score.npy')
        
        # Look for corresponding labels
        for dataset_folder in os.listdir(data_folder):
            dataset_path = os.path.join(data_folder, dataset_folder)
            if not os.path.isdir(dataset_path):
                continue
            
            # Try different label file names
            label_files = [
                os.path.join(dataset_path, 'labels.npy'),
                os.path.join(dataset_path, 'test_labels.npy'),
                os.path.join(dataset_path, 'labels.json'),
                os.path.join(dataset_path, 'test', 'labels.csv'),
            ]
            
            for label_file in label_files:
                if os.path.exists(label_file):
                    try:
                        if label_file.endswith('.npy'):
                            labels = np.load(label_file)
                        elif label_file.endswith('.json'):
                            import json
                            with open(label_file) as f:
                                label_data = json.load(f)
                                labels = np.array([v for v in label_data.values()])
                        elif label_file.endswith('.csv'):
                            import pandas as pd
                            df = pd.read_csv(label_file)
                            labels = df.iloc[:, -1].values
                        else:
                            continue
                        
                        metrics = extract_metrics_from_scores(scores, labels, dataset_folder)
                        results.append(metrics)
                        print(f"✓ {dataset_folder}: F1={metrics.get('f1', 0):.4f}, "
                              f"Precision={metrics.get('precision', 0):.4f}")
                        break
                    except Exception as e:
                        print(f"Warning: Could not load labels for {dataset_folder}: {e}")
    
    # Save results
    if results:
        df = pd.DataFrame(results)
        output_path = os.path.join('./results', output_file)
        os.makedirs('./results', exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print("\n" + "=" * 80)
        print(f"Metrics saved to: {output_path}")
        print("=" * 80)
        print("\nMetrics Summary:")
        print(df.to_string())
        
        return df
    else:
        print("No metrics were computed!")
        return None


def generate_metrics_from_saved_scores(
    score_path='results/score.npy',
    labels_path='results/labels.npy',
    dataset_name='SWaT',
    output_file='metrics_accuracy_precision.csv',
):
    if not (os.path.exists(score_path) and os.path.exists(labels_path)):
        return generate_metrics_from_npy_files(data_folder='./data', output_file=output_file)

    scores = np.load(score_path)
    labels = np.load(labels_path)
    metrics = extract_metrics_from_scores(scores, labels, dataset_name)
    df = pd.DataFrame([metrics])
    output_path = os.path.join('./results', output_file)
    os.makedirs('./results', exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Metrics saved to: {output_path}")
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    df_results = generate_metrics_from_saved_scores()
