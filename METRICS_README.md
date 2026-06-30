# Metrics Generation Guide

This folder contains three scripts to generate accuracy, precision, recall, F1, and ROC/AUC metrics and save them to a CSV file.

## Available Scripts

### 1. **simple_metrics.py** (Recommended to start)
**Most straightforward approach** - Works with preprocessed data already in your output folder.

```bash
python simple_metrics.py
```

**What it does:**
- Scans the `output_folder` (from constants) for preprocessed test data and labels
- Computes anomaly scores and generates predictions
- Calculates metrics: Accuracy, Precision, Recall, F1, ROC/AUC
- Saves results to `./results/metrics_accuracy_precision.csv`

**Output CSV columns:**
- Dataset
- Accuracy
- Precision
- Recall
- F1
- ROC/AUC
- TP, TN, FP, FN (confusion matrix)
- Total_Samples, Anomalies, Normal

---

### 2. **extract_metrics.py** (If you have pre-computed scores)
Use this if you already have anomaly scores computed and stored as `.npy` files.

```bash
python extract_metrics.py
```

**What it does:**
- Loads `score.npy` (if available)
- Matches scores with label files in the data folder
- Applies POT (Peak-Over-Threshold) method for adaptive thresholding
- Calculates metrics for each dataset
- Saves results to `./results/metrics_accuracy_precision.csv`

**Output CSV columns:**
- Dataset
- Model
- f1, precision, recall, ROC/AUC
- TP, TN, FP, FN
- method (POT or BestThreshold)
- threshold (used for anomaly detection)

---

### 3. **generate_metrics.py** (Full pipeline)
Complete end-to-end pipeline - trains/loads models and generates metrics.

```bash
python generate_metrics.py
```

**What it does:**
- Loads models (default: PUC) for each dataset
- Computes anomaly scores using the model
- Calculates metrics using POT method
- Saves results to `./results/metrics_accuracy_precision.csv`

**Requirements:**
- Models must be trained or pre-trained checkpoints must exist
- All dependencies from `requirements.txt` must be installed

**Output CSV columns:** Same as extract_metrics.py

---

## Quick Start

### Step 1: Check your data
Ensure your data is preprocessed. Look for files in the `output_folder` specified in `src/constants.py`:
```
output_folder/
├── synthetic/
│   ├── train.npy
│   ├── test.npy
│   └── labels.npy
├── SMD/
│   ├── machine-1-6_train.npy
│   ├── machine-1-6_test.npy
│   └── machine-1-6_labels.npy
└── ...
```

### Step 2: Run the metrics script
```bash
# Start with simple_metrics.py (least dependencies)
python simple_metrics.py
```

### Step 3: Check the results
Results will be saved to: `./results/metrics_accuracy_precision.csv`

```bash
# View the CSV file
cat results/metrics_accuracy_precision.csv
```

---

## Metrics Explanation

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Accuracy** | (TP + TN) / Total | Proportion of correct predictions |
| **Precision** | TP / (TP + FP) | Of predicted anomalies, how many are correct |
| **Recall** | TP / (TP + FN) | Of actual anomalies, how many are detected |
| **F1** | 2 × (Precision × Recall) / (Precision + Recall) | Harmonic mean of precision and recall |
| **ROC/AUC** | Area under the ROC curve | Overall classifier performance |

Where:
- **TP** (True Positives): Correctly detected anomalies
- **TN** (True Negatives): Correctly identified normal points
- **FP** (False Positives): Normal points detected as anomalies
- **FN** (False Negatives): Anomalies not detected

---

## Troubleshooting

### "Output folder not found"
- Check `src/constants.py` for the correct `output_folder` path
- Ensure data has been preprocessed

### "No preprocessed data found"
- Run the preprocessing script first: `python preprocess.py`
- Check that `.npy` files exist in the output folder

### "Module not found" errors
- Install dependencies: `pip install -r requirements.txt`
- Ensure you're running from the project root directory

### Custom Datasets
To add custom datasets, modify the scripts to specify dataset names:

```python
# In generate_metrics.py
test_datasets = ['synthetic', 'SMD', 'custom_dataset']
df_results = generate_metrics_csv(datasets=test_datasets)

# In simple_metrics.py - scripts will auto-detect from output_folder
```

---

## Output Example

```
Dataset,Accuracy,Precision,Recall,F1,ROC/AUC,TP,TN,FP,FN,Total_Samples,Anomalies,Normal
synthetic,0.8234,0.7156,0.8956,0.7978,0.8567,892,1024,345,127,2388,1019,1369
SMD,0.8912,0.8234,0.9123,0.8672,0.9034,1245,2156,256,145,3802,1390,2412
SMAP,0.7823,0.6945,0.7834,0.7370,0.7856,523,612,234,167,1536,690,846
```

---

## Customization

### Modify the output filename
```python
df_results = generate_simple_metrics_csv('my_custom_results.csv')
```

### Add more datasets to scan
Edit the dataset list in any script and run:
```python
test_datasets = ['synthetic', 'SMD', 'SMAP', 'MSL', 'NAB', 'UCR', 'WADI', 'SWaT']
```

### Change detection threshold
In `simple_metrics.py`, modify:
```python
threshold = np.percentile(anomaly_scores, 95)  # Change 95 to desired percentile
```

---

## Notes

- The metrics CSV file will be saved in `./results/` directory
- Each script creates its own results folder automatically
- You can run multiple scripts and compare results
- POT method (in extract_metrics.py and generate_metrics.py) automatically finds optimal threshold
- Simple metrics (simple_metrics.py) uses percentile-based threshold (95th percentile by default)

---

For questions or issues, check the script documentation in the code comments.
