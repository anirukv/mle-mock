import mlflow
import requests

client = mlflow.tracking.MlflowClient()


def get_model_metrics(model_name, alias):
    """Fetch model version and its metrics by alias"""
    try:
        # Get model version by alias (use lowercase)
        model_version = client.get_model_version_by_alias(model_name, alias)
        
        # Get the run associated with this model version
        run_id = model_version.run_id
        run = client.get_run(run_id)
        
        # Extract metrics
        metrics = run.data.metrics
        
        return {
            "model_name": model_version.name,
            "version": model_version.version,
            "accuracy": metrics.get("test_accuracy", 0.0),
            "f1": metrics.get("test_f1_score", 0.0),
            "run_id": run_id
        }
    except Exception as e:
        print(f"Error fetching {alias} model: {e}")
        return None


def compare_models(model_name="workspace.default.wine_quality_model"):
    """Compare champion and challenger models"""
    
    # Fetch both model versions
    champion_metrics = get_model_metrics(model_name, "champion")
    challenger_metrics = get_model_metrics(model_name, "challenger")
    
    if not champion_metrics or not challenger_metrics:
        print("❌ Error: Could not fetch both model versions")
        return None
    
    print(f"✅ Champion: Version {champion_metrics['version']}")
    print(f"✅ Challenger: Version {challenger_metrics['version']}")
    
    return {
        "champion": champion_metrics,
        "challenger": challenger_metrics
    }


def generate_md(metrics):
    """Generate markdown comparison report"""
    winner = "Challenger" if metrics["challenger"]["f1"] > metrics["champion"]["f1"] else "Champion"

    md = f"""# 🧪 Model Comparison Report

## 📊 Metrics

| Metric   | Champion | Challenger | Difference |
|----------|----------|------------|------------|
| Accuracy | {metrics['champion']['accuracy']:.4f} | {metrics['challenger']['accuracy']:.4f} | {metrics['challenger']['accuracy'] - metrics['champion']['accuracy']:+.4f} |
| F1 Score | {metrics['champion']['f1']:.4f} | {metrics['challenger']['f1']:.4f} | {metrics['challenger']['f1'] - metrics['champion']['f1']:+.4f} |

## 🏆 Winner
**{winner}** model performs better based on F1 score

## 📋 Model Details

### Champion
- Version: {metrics['champion']['version']}
- Run ID: {metrics['champion']['run_id'][:8]}...

### Challenger
- Version: {metrics['challenger']['version']}
- Run ID: {metrics['challenger']['run_id'][:8]}...

## 📌 Notes
- Models loaded from Unity Catalog
- Evaluated on same test dataset
- Comparison based on test metrics
"""

    with open("report.md", "w") as f:
        f.write(md)
    
    print("\n✅ Report generated: report.md")
    return md


# Main execution
if __name__ == "__main__":
    print("🚀 Starting model comparison...")
    
    # Compare models
    metrics = compare_models()
    
    if metrics:
        # Generate report
        report = generate_md(metrics)
        print("\n" + "="*60)
        print(report)
        print("="*60)
    else:
        print("❌ Comparison failed")
