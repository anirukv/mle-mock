# Model Comparison CI/CD Pipeline

## Overview

This repository contains a GitHub Actions CI/CD pipeline that automatically compares the **Champion** and **Challenger** versions of the `workspace.default.wine_quality_model` on every push to the main branch.

## 🎯 Features

* **Automated Comparison**: Triggers on push to main/develop branches
* **Comprehensive Metrics**: Compares accuracy, F1 score, ROC AUC, and other metrics
* **Visual Reports**: Generates charts and graphs for easy interpretation
* **Multiple Formats**: HTML report, JSON data, and Markdown summary
* **PR Integration**: Automatically comments comparison results on pull requests
* **Artifact Storage**: Saves reports for 30 days in GitHub Actions

## 📁 Project Structure

```
.
├── .github/
│   └── workflows/
│       └── model-comparison.yml    # GitHub Actions workflow
├── scripts/
│   └── compare_models.py           # Model comparison script
├── reports/                        # Generated reports (gitignored)
│   ├── model_comparison_report.html
│   ├── model_comparison_report.json
│   ├── model_comparison_summary.md
│   ├── metrics_comparison.png
│   └── percent_change.png
├── requirements.txt                # Python dependencies
└── MODEL_COMPARISON_README.md      # This file
```

## 🚀 Setup

### Prerequisites

1. **Databricks Workspace** with MLflow Model Registry
2. **GitHub Repository** with Actions enabled
3. **Model Aliases**: Ensure your model has `champion` and `challenger` aliases set

### GitHub Secrets Configuration

Add these secrets to your GitHub repository:

1. Go to **Settings** → **Secrets and variables** → **Actions**
2. Add the following secrets:

| Secret Name | Description | Example |
|-------------|-------------|---------|
| `DATABRICKS_HOST` | Your Databricks workspace URL | `https://adb-1234567890123456.7.azuredatabricks.net` |
| `DATABRICKS_TOKEN` | Personal access token or service principal token | `dapi1234567890ab...` |

### Setting Model Aliases in Databricks

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "workspace.default.wine_quality_model"

# Set champion alias (your current production model)
client.set_registered_model_alias(model_name, "champion", version=1)

# Set challenger alias (your new candidate model)
client.set_registered_model_alias(model_name, "challenger", version=2)
```

## 🔄 Workflow Triggers

The pipeline runs automatically when:

* **Push** to `main` or `develop` branches
* Changes to files in `models/**` or `scripts/compare_models.py`
* **Manual trigger** via GitHub Actions UI (workflow_dispatch)

## 📊 Generated Reports

### 1. HTML Report (`model_comparison_report.html`)
* Comprehensive visual report with tables and charts
* Side-by-side metric comparison
* Recommendation (Promote Challenger / Keep Champion)

### 2. JSON Report (`model_comparison_report.json`)
* Machine-readable format for downstream processing
* Complete metric data and metadata
* Timestamp and model version information

### 3. Markdown Summary (`model_comparison_summary.md`)
* Concise summary for PR comments
* Top 5 key metrics
* Quick recommendation

### 4. Visualizations
* `metrics_comparison.png`: Bar chart comparing all metrics
* `percent_change.png`: Horizontal bar chart showing % change

## 🎨 Sample Output

```
🚀 Starting Model Comparison Pipeline...

📦 Fetching model versions for: workspace.default.wine_quality_model
✅ Champion: Version 1
✅ Challenger: Version 2

📊 Extracting metrics...
✅ Champion metrics: 8 metrics found
✅ Challenger metrics: 8 metrics found

🔍 Comparing metrics...

📝 Generating reports...
✅ Visualizations saved to reports/
✅ HTML report saved to reports/model_comparison_report.html
✅ Markdown summary saved to reports/model_comparison_summary.md

✅ Model comparison complete!
💡 Recommendation: Promote Challenger
```

## 🧪 Running Locally

### Option 1: Using the Script Directly

```bash
# Set environment variables
export DATABRICKS_HOST="https://your-workspace.databricks.com"
export DATABRICKS_TOKEN="your-token"
export MODEL_NAME="workspace.default.wine_quality_model"

# Install dependencies
pip install -r requirements.txt

# Run comparison
python scripts/compare_models.py
```

### Option 2: Testing in Databricks Notebook

```python
# In a Databricks notebook
%run ./scripts/compare_models.py
```

## 📈 Metrics Compared

The script compares the following metrics (if available):

* **test_accuracy**: Overall prediction accuracy
* **test_precision**: Precision score
* **test_recall**: Recall score
* **test_f1_score**: F1 score (harmonic mean of precision and recall)
* **test_roc_auc**: Area under ROC curve
* **train_accuracy**: Training set accuracy
* **validation_accuracy**: Validation set accuracy
* Custom metrics logged during training

## 🎯 Promotion Decision Logic

The pipeline recommends **"Promote Challenger"** if:

* Challenger improves on ≥2 of the 3 key metrics:
  - `test_accuracy`
  - `test_f1_score`
  - `test_roc_auc`

Otherwise, it recommends **"Keep Champion"**.

## 🔧 Customization

### Modify Comparison Logic

Edit `scripts/compare_models.py` and update the `generate_html_report()` function:

```python
# Example: Change threshold
key_metrics = ['test_accuracy', 'test_f1_score', 'test_roc_auc']
improvements = sum(1 for m in key_metrics 
                  if m in comparison_data 
                  and comparison_data[m]['difference'] > 0.02)  # 2% threshold
```

### Add More Metrics

Ensure your model training script logs additional metrics:

```python
import mlflow

with mlflow.start_run():
    # ... training code ...
    mlflow.log_metric("custom_metric", value)
```

### Change Workflow Triggers

Edit `.github/workflows/model-comparison.yml`:

```yaml
on:
  push:
    branches:
      - main
      - staging  # Add more branches
  schedule:
    - cron: '0 0 * * *'  # Daily at midnight
```

## 🐛 Troubleshooting

### Issue: "Could not retrieve champion/challenger versions"

**Solution**: Ensure model aliases are set correctly:

```python
from mlflow.tracking import MlflowClient
client = MlflowClient()
client.set_registered_model_alias("workspace.default.wine_quality_model", "champion", version=X)
client.set_registered_model_alias("workspace.default.wine_quality_model", "challenger", version=Y)
```

### Issue: "No metrics found"

**Solution**: Verify metrics are logged during model training:

```python
mlflow.log_metric("test_accuracy", accuracy)
mlflow.log_metric("test_f1_score", f1)
```

### Issue: Authentication errors

**Solution**: Check GitHub secrets are set correctly and token has proper permissions.

## 📚 Additional Resources

* [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
* [GitHub Actions Documentation](https://docs.github.com/en/actions)
* [Databricks MLflow Guide](https://docs.databricks.com/mlflow/index.html)

## 📝 License

This is a mock CI/CD pipeline for demonstration purposes.

---

**Questions?** Open an issue or contact the ML Platform team.
