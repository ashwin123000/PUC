"""
Generate metrics (accuracy, precision, recall, F1, ROC/AUC) for all datasets
and save them to a CSV file.
"""

import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from src.models import *
from src.constants import *
from src.pot import pot_eval, calc_point2point
from src.data_utils import load_processed_dataset
from src.utils import *
from src.parser import args
from torch.utils.data import DataLoader
from pprint import pprint


def convert_to_windows(data, model):
    """Convert data to windows based on model's window size."""
    windows = []
    w_size = model.n_window
    for i, g in enumerate(data):
        if i >= w_size:
            w = data[i - w_size:i]  # cut
        else:
            w = torch.cat([data[0].repeat(w_size - i, 1), data[0:i]])  # pad
        if 'PUC' in model.name or 'DTAAD' in model.name or 'Attention' in model.name or 'TranAD' in model.name:
            windows.append(w)
        else:
            windows.append(w.view(-1))
    return torch.stack(windows)


def load_dataset(dataset):
    """Load train, test, and labels for a dataset."""
    try:
        train_loader, test_loader, labels, feature_names = load_processed_dataset(dataset)
        return train_loader, test_loader, labels, feature_names
    except Exception as exc:
        print(f"Warning: {exc}")
        return None


def backprop(epoch, model, data, dataO, optimizer, scheduler, training=False):
    """Simplified backprop function for inference."""
    l = nn.MSELoss(reduction='none')
    if model.name in ['LSTM_NDT', 'LSTM_Univariate', 'GRU', 'LSTM_AD']:
        if training:
            return 0, 0
        else:
            model.to(torch.device(args.Device))
            ae1s, y_pred = [], []
            for d in data:
                ae1 = model(d.to(torch.device(args.Device)))
                y_pred.append(ae1[-1])
                ae1s.append(ae1)
            ae1s, y_pred = torch.stack(ae1s), torch.stack(y_pred)
            loss = torch.mean(l(ae1s, data), axis=1)
            return loss.detach().cpu().numpy(), y_pred.detach().cpu().numpy()
    else:
        # Generic implementation for other models
        model.to(torch.device(args.Device))
        if training:
            return 0, 0
        else:
            outputs = []
            for d in data:
                d = d.to(torch.device(args.Device))
                output = model(d)
                if isinstance(output, tuple):
                    output = output[0]
                outputs.append(output)
            outputs = torch.stack(outputs)
            loss = torch.mean(l(outputs, data.to(torch.device(args.Device))), axis=1)
            return loss.detach().cpu().numpy(), outputs.detach().cpu().numpy()


def calculate_metrics(dataset_name, model_name='PUC', verbose=False):
    """Calculate metrics for a specific dataset."""
    try:
        # Load dataset
        result = load_dataset(dataset_name)
        if result is None:
            return None
        
        train_loader, test_loader, labels, feature_names = result
        
        if verbose:
            print(f"\nProcessing dataset: {dataset_name}")
        
        # Load model
        save_path = f"./results/{dataset_name}/"
        os.makedirs(save_path, exist_ok=True)
        
        try:
            if model_name == 'PUC':
                model = PUC(labels.shape[1], dataset_name, save_path, feature_names).double()
            else:
                model_class = globals()[model_name]
                model = model_class(labels.shape[1]).double()
        except Exception as e:
            if verbose:
                print(f"Error loading model {model_name}: {e}")
            return None
        
        # Prepare data
        trainD, testD = next(iter(train_loader)), next(iter(test_loader))
        trainO, testO = trainD, testD
        
        if model.name in ['Attention', 'DAGMM', 'USAD', 'MSCRED', 'CAE_M', 'GDN', 'MTAD_GAT',
                          'MAD_GAN', 'TranAD', 'DTAAD'] or 'PUC' in model.name:
            trainD, testD = convert_to_windows(trainD, model), convert_to_windows(testD, model)
        
        # Get predictions
        optimizer = torch.optim.AdamW(model.parameters(), lr=model.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9)
        
        lossT, _ = backprop(0, model, trainD, trainO, optimizer, scheduler, training=False)
        loss, _ = backprop(0, model, testD, testO, optimizer, scheduler, training=False)
        
        # Calculate metrics
        lossTfinal = np.mean(lossT, axis=1)
        lossFinal = np.mean(loss, axis=1)
        labelsFinal = (np.sum(labels, axis=1) >= 1) + 0
        
        result_dict, _ = pot_eval(lossTfinal, lossFinal, labelsFinal)
        
        if verbose:
            print(f"Metrics for {dataset_name}:")
            pprint(result_dict)
        
        return result_dict
        
    except Exception as e:
        print(f"Error processing {dataset_name}: {e}")
        return None


def generate_metrics_csv(datasets=None, model_name='PUC', output_file='metrics_results.csv'):
    """
    Generate metrics for multiple datasets and save to CSV.
    
    Args:
        datasets: List of dataset names. If None, use default datasets.
        model_name: Name of the model to use
        output_file: Output CSV filename
    """
    if datasets is None:
        datasets = ['synthetic', 'SMD', 'SMAP', 'MSL', 'NAB', 'UCR', 'WADI', 'SWaT']
    
    results = []
    
    print(f"Generating metrics for {len(datasets)} datasets using model {model_name}...")
    print("-" * 80)
    
    for dataset in tqdm(datasets):
        metrics = calculate_metrics(dataset, model_name, verbose=False)
        if metrics is not None:
            row = {'Dataset': dataset, 'Model': model_name}
            row.update(metrics)
            results.append(row)
            print(f"✓ {dataset}: F1={metrics.get('f1', 0):.4f}, "
                  f"Precision={metrics.get('precision', 0):.4f}, "
                  f"Recall={metrics.get('recall', 0):.4f}, "
                  f"ROC/AUC={metrics.get('ROC/AUC', 0):.4f}")
        else:
            print(f"✗ {dataset}: Failed to compute metrics")
    
    if results:
        df = pd.DataFrame(results)
        
        # Reorder columns for better readability
        column_order = ['Dataset', 'Model', 'f1', 'precision', 'recall', 'ROC/AUC', 
                        'TP', 'TN', 'FP', 'FN']
        available_columns = [col for col in column_order if col in df.columns]
        df = df[available_columns + [col for col in df.columns if col not in available_columns]]
        
        # Save to CSV
        output_path = os.path.join('./results', output_file)
        os.makedirs('./results', exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print("\n" + "=" * 80)
        print(f"Metrics saved to: {output_path}")
        print("=" * 80)
        print("\nSummary Statistics:")
        print(df[['Dataset', 'f1', 'precision', 'recall', 'ROC/AUC']].to_string())
        
        return df
    else:
        print("No metrics were computed successfully!")
        return None


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate anomaly metrics from processed datasets')
    parser.add_argument('--dataset', action='append', dest='datasets', help='dataset to evaluate')
    parser.add_argument('--model', default='PUC', help='model to instantiate')
    parser.add_argument('--output-file', default='metrics_accuracy_precision.csv', help='CSV output filename')
    cli_args = parser.parse_args()

    selected_datasets = cli_args.datasets or ['SWaT']
    df_results = generate_metrics_csv(
        datasets=selected_datasets,
        model_name=cli_args.model,
        output_file=cli_args.output_file
    )
