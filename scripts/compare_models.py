#!/usr/bin/env python3
"""
Model Comparison Script: Champion vs Challenger
Compares two model versions and generates a comprehensive report
"""

import os
import json
import mlflow
from mlflow.tracking import MlflowClient
from databricks.sdk import WorkspaceClient
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def setup_mlflow():
    """Configure MLflow connection"""
    databricks_host = os.getenv('DATABRICKS_HOST')
    databricks_token = os.getenv('DATABRICKS_TOKEN')
    
    if databricks_host and databricks_token:
        # Set tracking URI to databricks
        mlflow.set_tracking_uri("databricks")
        # Configure credentials
        os.environ['DATABRICKS_HOST'] = databricks_host
        os.environ['DATABRICKS_TOKEN'] = databricks_token
    else:
        # Assume running in Databricks notebook with implicit auth
        mlflow.set_tracking_uri("databricks")
    
    return MlflowClient()


def get_model_version_by_alias(client, model_name, alias):
    """Retrieve model version by alias (champion/challenger)"""
    try:
        model_version = client.get_model_version_by_alias(model_name, alias)
        return model_version
    except Exception as e:
        print(f"Error retrieving {alias} model: {e}")
        return None


def load_model(model_uri):
    """Load MLflow model"""
    try:
        return mlflow.pyfunc.load_model(model_uri)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def get_model_metrics(client, model_name, version):
    """Extract metrics from model run"""
    try:
        run_id = client.get_model_version(model_name, version).run_id
        run = client.get_run(run_id)
        return run.data.metrics
    except Exception as e:
        print(f"Error getting metrics for version {version}: {e}")
        return {}


def compare_metrics(champion_metrics, challenger_metrics):
    """Compare metrics between champion and challenger"""
    comparison = {}
    all_metrics = set(champion_metrics.keys()) | set(challenger_metrics.keys())
    
    for metric in all_metrics:
        champ_val = champion_metrics.get(metric, 0)
        chall_val = challenger_metrics.get(metric, 0)
        diff = chall_val - champ_val
        pct_change = (diff / champ_val * 100) if champ_val != 0 else 0
        
        comparison[metric] = {
            'champion': champ_val,
            'challenger': chall_val,
            'difference': diff,
            'percent_change': pct_change
        }
    
    return comparison


def generate_visualizations(comparison_data, output_dir='reports'):
    """Generate comparison visualizations"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare data for plotting
    metrics = list(comparison_data.keys())
    champion_vals = [comparison_data[m]['champion'] for m in metrics]
    challenger_vals = [comparison_data[m]['challenger'] for m in metrics]
    
    # Create comparison bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, champion_vals, width, label='Champion', alpha=0.8, color='#1f77b4')
    ax.bar(x + width/2, challenger_vals, width, label='Challenger', alpha=0.8, color='#ff7f0e')
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Champion vs Challenger Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create percent change chart
    fig, ax = plt.subplots(figsize=(12, 6))
    pct_changes = [comparison_data[m]['percent_change'] for m in metrics]
    colors = ['green' if pc > 0 else 'red' for pc in pct_changes]
    
    ax.barh(metrics, pct_changes, color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xlabel('Percent Change (%)', fontsize=12)
    ax.set_title('Challenger Performance Change vs Champion', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/percent_change.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Visualizations saved to {output_dir}/")


def generate_html_report(model_name, champion_info, challenger_info, comparison_data, output_dir='reports'):
    """Generate HTML report"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine recommendation
    key_metrics = ['test_accuracy', 'test_f1_score', 'test_roc_auc']
    improvements = sum(1 for m in key_metrics if m in comparison_data and comparison_data[m]['difference'] > 0)
    recommendation = "Promote Challenger" if improvements >= 2 else "Keep Champion"
    
    html_content = f'''
<!DOCTYPE html>
<html>
<head>
    <title>Model Comparison Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #1f77b4; border-bottom: 3px solid #1f77b4; padding-bottom: 10px; }}
        h2 {{ color: #333; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #1f77b4; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .positive {{ color: green; font-weight: bold; }}
        .negative {{ color: red; font-weight: bold; }}
        .recommendation {{ background: #e8f4f8; padding: 20px; border-left: 4px solid #1f77b4; margin: 20px 0; }}
        .metric-card {{ display: inline-block; margin: 10px; padding: 15px; background: #f9f9f9; border-radius: 5px; }}
        img {{ max-width: 100%; margin: 20px 0; border: 1px solid #ddd; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🏆 Model Comparison Report</h1>
        <p><strong>Model:</strong> {model_name}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
        
        <h2>📊 Model Versions</h2>
        <div class="metric-card">
            <h3>Champion</h3>
            <p><strong>Version:</strong> {champion_info.get('version', 'N/A')}</p>
            <p><strong>Run ID:</strong> {champion_info.get('run_id', 'N/A')[:8]}...</p>
        </div>
        <div class="metric-card">
            <h3>Challenger</h3>
            <p><strong>Version:</strong> {challenger_info.get('version', 'N/A')}</p>
            <p><strong>Run ID:</strong> {challenger_info.get('run_id', 'N/A')[:8]}...</p>
        </div>
        
        <div class="recommendation">
            <h2>💡 Recommendation: {recommendation}</h2>
            <p>Based on comparison of key performance metrics.</p>
        </div>
        
        <h2>📈 Metrics Comparison</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Champion</th>
                <th>Challenger</th>
                <th>Difference</th>
                <th>% Change</th>
            </tr>
'''
    
    for metric, values in comparison_data.items():
        diff_class = 'positive' if values['difference'] > 0 else 'negative'
        html_content += f'''
            <tr>
                <td>{metric}</td>
                <td>{values['champion']:.4f}</td>
                <td>{values['challenger']:.4f}</td>
                <td class="{diff_class}">{values['difference']:+.4f}</td>
                <td class="{diff_class}">{values['percent_change']:+.2f}%</td>
            </tr>
'''
    
    html_content += '''
        </table>
        
        <h2>📊 Visualizations</h2>
        <img src="metrics_comparison.png" alt="Metrics Comparison">
        <img src="percent_change.png" alt="Percent Change">
    </div>
</body>
</html>
'''
    
    with open(f'{output_dir}/model_comparison_report.html', 'w') as f:
        f.write(html_content)
    
    print(f"✅ HTML report saved to {output_dir}/model_comparison_report.html")
    return recommendation


def generate_markdown_summary(comparison_data, recommendation, output_dir='reports'):
    """Generate markdown summary for PR comments"""
    os.makedirs(output_dir, exist_ok=True)
    
    md_content = f'''## 🏆 Model Comparison Summary

**Recommendation:** {"✅ Promote Challenger" if "Promote" in recommendation else "⚠️ Keep Champion"}

### Key Metrics

| Metric | Champion | Challenger | Change |
|--------|----------|-----------|--------|
'''
    
    for metric, values in list(comparison_data.items())[:5]:  # Top 5 metrics
        emoji = "📈" if values['difference'] > 0 else "📉"
        md_content += f"| {emoji} {metric} | {values['champion']:.4f} | {values['challenger']:.4f} | {values['percent_change']:+.2f}% |\n"
    
    md_content += '''
### Next Steps
'''
    
    if "Promote" in recommendation:
        md_content += "- ✅ Challenger model shows improvement\n- Consider promoting to champion\n"
    else:
        md_content += "- ⚠️ Challenger needs improvement\n- Review model training and features\n"
    
    with open(f'{output_dir}/model_comparison_summary.md', 'w') as f:
        f.write(md_content)
    
    print(f"✅ Markdown summary saved to {output_dir}/model_comparison_summary.md")


def main():
    """Main comparison workflow"""
    print("🚀 Starting Model Comparison Pipeline...")
    
    # Configuration
    model_name = os.getenv('MODEL_NAME', 'workspace.default.wine_quality_model')
    
    # Setup
    client = setup_mlflow()
    
    # Get model versions
    print(f"\n📦 Fetching model versions for: {model_name}")
    champion_version = get_model_version_by_alias(client, model_name, 'champion')
    challenger_version = get_model_version_by_alias(client, model_name, 'challenger')
    
    if not champion_version or not challenger_version:
        print("❌ Error: Could not retrieve both champion and challenger versions")
        exit(1)
    
    print(f"✅ Champion: Version {champion_version.version}")
    print(f"✅ Challenger: Version {challenger_version.version}")
    
    # Get metrics
    print("\n📊 Extracting metrics...")
    champion_metrics = get_model_metrics(client, model_name, champion_version.version)
    challenger_metrics = get_model_metrics(client, model_name, challenger_version.version)
    
    # Compare
    print("\n🔍 Comparing metrics...")
    comparison_data = compare_metrics(champion_metrics, challenger_metrics)
    
    # Generate outputs
    print("\n📝 Generating reports...")
    generate_visualizations(comparison_data)
    
    champion_info = {'version': champion_version.version, 'run_id': champion_version.run_id}
    challenger_info = {'version': challenger_version.version, 'run_id': challenger_version.run_id}
    
    recommendation = generate_html_report(model_name, champion_info, challenger_info, comparison_data)
    generate_markdown_summary(comparison_data, recommendation)
    
    # Save JSON report
    report_data = {
        'model_name': model_name,
        'timestamp': datetime.now().isoformat(),
        'champion': champion_info,
        'challenger': challenger_info,
        'comparison': comparison_data,
        'recommendation': recommendation
    }
    
    os.makedirs('reports', exist_ok=True)
    with open('reports/model_comparison_report.json', 'w') as f:
        json.dump(report_data, f, indent=2)
    
    print("\n✅ Model comparison complete!")
    print(f"📄 Reports generated in ./reports/")
    print(f"💡 Recommendation: {recommendation}")


if __name__ == '__main__':
    main()
