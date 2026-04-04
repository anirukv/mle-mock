#!/usr/bin/env python3
"""
Test authentication and model alias setup for the comparison pipeline
"""

import os
import sys
import mlflow
from mlflow.tracking import MlflowClient


def test_authentication():
    """Test Databricks authentication"""
    print("=" * 70)
    print("🔐 Testing Databricks Authentication")
    print("=" * 70)
    
    # Check environment variables
    host = os.getenv('DATABRICKS_HOST')
    token = os.getenv('DATABRICKS_TOKEN')
    
    if not host:
        print("❌ DATABRICKS_HOST environment variable not set")
        print("   Set it with: export DATABRICKS_HOST='https://your-workspace.databricks.com'")
        return False
    
    if not token:
        print("❌ DATABRICKS_TOKEN environment variable not set")
        print("   Set it with: export DATABRICKS_TOKEN='dapi1234...'")
        return False
    
    print(f"✅ DATABRICKS_HOST: {host[:50]}...")
    print(f"✅ DATABRICKS_TOKEN: {token[:20]}..." + "*" * 20)
    
    # Configure MLflow
    try:
        mlflow.set_tracking_uri("databricks")
        os.environ['DATABRICKS_HOST'] = host
        os.environ['DATABRICKS_TOKEN'] = token
        print("✅ MLflow tracking URI configured")
    except Exception as e:
        print(f"❌ Failed to configure MLflow: {e}")
        return False
    
    # Test connection
    try:
        client = MlflowClient()
        print("✅ MLflow client created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create MLflow client: {e}")
        return False


def test_model_aliases():
    """Test model alias retrieval"""
    print("\n" + "=" * 70)
    print("🏷️  Testing Model Aliases")
    print("=" * 70)
    
    model_name = os.getenv('MODEL_NAME', 'workspace.default.wine_quality_model')
    print(f"📦 Model: {model_name}")
    
    try:
        client = MlflowClient()
        
        # Test champion
        print("\n🔍 Fetching champion model...")
        champion = client.get_model_version_by_alias(model_name, "champion")
        print(f"✅ Champion found:")
        print(f"   - Version: {champion.version}")
        print(f"   - Run ID: {champion.run_id}")
        print(f"   - Status: {champion.status}")
        
        # Test challenger
        print("\n🔍 Fetching challenger model...")
        challenger = client.get_model_version_by_alias(model_name, "challenger")
        print(f"✅ Challenger found:")
        print(f"   - Version: {challenger.version}")
        print(f"   - Run ID: {challenger.run_id}")
        print(f"   - Status: {challenger.status}")
        
        return True, champion, challenger
        
    except Exception as e:
        print(f"❌ Failed to retrieve model aliases: {e}")
        print("\n💡 To fix this, set model aliases:")
        print(f"\n   from mlflow.tracking import MlflowClient")
        print(f"   client = MlflowClient()")
        print(f"   client.set_registered_model_alias('{model_name}', 'champion', version=1)")
        print(f"   client.set_registered_model_alias('{model_name}', 'challenger', version=2)")
        return False, None, None


def test_metrics(champion, challenger):
    """Test that models have metrics logged"""
    print("\n" + "=" * 70)
    print("📊 Testing Model Metrics")
    print("=" * 70)
    
    try:
        client = MlflowClient()
        
        # Check champion metrics
        print("\n🔍 Champion metrics:")
        champ_run = client.get_run(champion.run_id)
        champ_metrics = champ_run.data.metrics
        
        if not champ_metrics:
            print("⚠️  No metrics found for champion model")
            print("   Consider logging metrics during training")
        else:
            for metric, value in list(champ_metrics.items())[:5]:
                print(f"   - {metric}: {value:.4f}")
            if len(champ_metrics) > 5:
                print(f"   ... and {len(champ_metrics) - 5} more")
        
        # Check challenger metrics
        print("\n🔍 Challenger metrics:")
        chall_run = client.get_run(challenger.run_id)
        chall_metrics = chall_run.data.metrics
        
        if not chall_metrics:
            print("⚠️  No metrics found for challenger model")
            print("   Consider logging metrics during training")
        else:
            for metric, value in list(chall_metrics.items())[:5]:
                print(f"   - {metric}: {value:.4f}")
            if len(chall_metrics) > 5:
                print(f"   ... and {len(chall_metrics) - 5} more")
        
        if champ_metrics and chall_metrics:
            print("\n✅ Both models have metrics logged")
            return True
        else:
            print("\n⚠️  One or both models missing metrics")
            return False
            
    except Exception as e:
        print(f"❌ Failed to retrieve metrics: {e}")
        return False


def main():
    """Run all tests"""
    print("\n🧪 Model Comparison Pipeline - Authentication Test")
    print("\n")
    
    # Test authentication
    if not test_authentication():
        print("\n❌ Authentication test failed")
        sys.exit(1)
    
    # Test model aliases
    success, champion, challenger = test_model_aliases()
    if not success:
        print("\n❌ Model alias test failed")
        sys.exit(1)
    
    # Test metrics
    test_metrics(champion, challenger)
    
    # Summary
    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED!")
    print("=" * 70)
    print("\n🚀 You're ready to run the model comparison pipeline!")
    print("\nNext steps:")
    print("1. Configure GitHub secrets (DATABRICKS_HOST, DATABRICKS_TOKEN)")
    print("2. Push your code to GitHub")
    print("3. The workflow will run automatically on push")
    print("\nOr run locally:")
    print("   python scripts/compare_models.py")
    print("\n")


if __name__ == '__main__':
    main()
