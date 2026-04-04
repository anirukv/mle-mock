#!/usr/bin/env python3
"""
Check user permissions and diagnose authentication issues
"""

import os
import sys
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import ApiClient, Config
import mlflow
from mlflow.tracking import MlflowClient


def check_basic_auth():
    """Check if basic authentication works"""
    print("=" * 70)
    print("🔐 Step 1: Checking Basic Authentication")
    print("=" * 70)
    
    host = os.getenv('DATABRICKS_HOST')
    token = os.getenv('DATABRICKS_TOKEN')
    
    if not host or not token:
        print("❌ Environment variables not set")
        print("\nSet them with:")
        print("  export DATABRICKS_HOST='https://your-workspace.databricks.com'")
        print("  export DATABRICKS_TOKEN='your-token'")
        return False
    
    print(f"✅ DATABRICKS_HOST: {host}")
    print(f"✅ DATABRICKS_TOKEN: {token[:20]}..." + "*" * 20)
    
    try:
        # Try basic workspace API call
        w = WorkspaceClient(host=host, token=token)
        current_user = w.current_user.me()
        print(f"\n✅ Authentication successful!")
        print(f"   User: {current_user.user_name}")
        print(f"   Active: {current_user.active}")
        return True
    except Exception as e:
        print(f"\n❌ Authentication failed: {e}")
        if "403" in str(e):
            print("\n💡 This is a 403 Forbidden error - your token doesn't have")
            print("   the required permissions. See solutions below.")
        return False


def check_model_registry_access():
    """Check if user can access Model Registry"""
    print("\n" + "=" * 70)
    print("📦 Step 2: Checking Model Registry Access")
    print("=" * 70)
    
    try:
        # Configure MLflow
        mlflow.set_tracking_uri("databricks")
        client = MlflowClient()
        
        # Try to list registered models
        print("\n🔍 Attempting to list registered models...")
        models = client.search_registered_models(max_results=5)
        
        if models:
            print(f"\n✅ Can access Model Registry!")
            print(f"   Found {len(models)} model(s):")
            for model in models:
                print(f"   - {model.name}")
            return True
        else:
            print("\n⚠️  Can access Model Registry but no models found")
            print("   You may need to register models first")
            return True
            
    except Exception as e:
        error_msg = str(e)
        print(f"\n❌ Cannot access Model Registry: {e}")
        
        if "403" in error_msg or "does not have required scopes" in error_msg:
            print("\n" + "!" * 70)
            print("⚠️  PAT TOKEN MISSING REQUIRED SCOPES")
            print("!" * 70)
            print("\nYour token doesn't have permission to access Model Registry.")
            print("\n🔧 SOLUTIONS:")
            print("\n1️⃣  Check your user permissions:")
            print("   - Ask your workspace admin to grant Model Registry access")
            print("   - Required permissions: Can USE Model Registry")
            print("\n2️⃣  Regenerate your PAT token:")
            print("   - Go to: User Settings → Developer → Access tokens")
            print("   - Delete old token")
            print("   - Generate new token")
            print("   - Update GitHub secret with new token")
            print("\n3️⃣  Verify you're creating a WORKSPACE-level token:")
            print("   - Create from workspace settings, NOT account console")
            print("   - Workspace-level PATs inherit your user permissions")
            print("\n4️⃣  Use Service Principal (recommended for production):")
            print("   - See SETUP_GUIDE.md for Service Principal setup")
            
        return False


def check_specific_model():
    """Check if specific model exists and is accessible"""
    print("\n" + "=" * 70)
    print("🎯 Step 3: Checking Specific Model Access")
    print("=" * 70)
    
    model_name = os.getenv('MODEL_NAME', 'workspace.default.wine_quality_model')
    print(f"\nModel: {model_name}")
    
    try:
        client = MlflowClient()
        
        # Try to get model
        print("\n🔍 Checking if model exists...")
        versions = client.search_model_versions(f"name='{model_name}'")
        
        if not versions:
            print(f"\n⚠️  Model '{model_name}' not found")
            print("\n💡 Create the model first:")
            print("   import mlflow")
            print("   mlflow.register_model('runs:/<run_id>/model', 'workspace.default.wine_quality_model')")
            return False
        
        print(f"\n✅ Model exists with {len(versions)} version(s)")
        
        # Check for aliases
        print("\n🔍 Checking for champion/challenger aliases...")
        try:
            champion = client.get_model_version_by_alias(model_name, "champion")
            print(f"   ✅ Champion alias: Version {champion.version}")
        except:
            print("   ❌ Champion alias not set")
        
        try:
            challenger = client.get_model_version_by_alias(model_name, "challenger")
            print(f"   ✅ Challenger alias: Version {challenger.version}")
        except:
            print("   ❌ Challenger alias not set")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error checking model: {e}")
        return False


def provide_fix_instructions():
    """Provide detailed fix instructions"""
    print("\n" + "=" * 70)
    print("🛠️  HOW TO FIX THE 403 ERROR")
    print("=" * 70)
    
    print("\n📋 OPTION 1: Fix User Permissions (Ask Admin)")
    print("-" * 70)
    print("\nAsk your Databricks workspace administrator to:")
    print("\n1. Go to: Admin Settings → Users → [Your User]")
    print("2. Grant permissions:")
    print("   ✅ Can use Unity Catalog")
    print("   ✅ Can use Model Registry")
    print("   ✅ Can access workspace")
    print("\n3. For the specific model, grant:")
    print("   ✅ Read permissions on the model")
    print("   ✅ Read permissions on the catalog/schema")
    
    print("\n📋 OPTION 2: Regenerate PAT Token (Self-Service)")
    print("-" * 70)
    print("\n1. Log into Databricks workspace")
    print("2. Go to: Settings → User Settings → Developer → Access tokens")
    print("3. Revoke old token")
    print("4. Click 'Generate new token':")
    print("   - Comment: 'GitHub Actions Model Comparison'")
    print("   - Lifetime: 90 days (or as needed)")
    print("5. Copy the new token")
    print("6. Update GitHub secret:")
    print("   - Go to: GitHub repo → Settings → Secrets → Actions")
    print("   - Update DATABRICKS_TOKEN with new value")
    
    print("\n📋 OPTION 3: Use Service Principal (Production)")
    print("-" * 70)
    print("\nService Principals are better for CI/CD:")
    print("\n1. Create Service Principal:")
    print("   databricks service-principals create \\")
    print("     --display-name 'github-actions-model-comparison'")
    print("\n2. Grant permissions to Service Principal")
    print("\n3. Generate token for Service Principal")
    print("\n4. Update GitHub secrets")
    print("\nSee SETUP_GUIDE.md for detailed Service Principal setup.")
    
    print("\n📋 OPTION 4: Check Token Source")
    print("-" * 70)
    print("\nMake sure you're creating a WORKSPACE token, not ACCOUNT token:")
    print("\n✅ Correct: Create from workspace UI")
    print("   https://your-workspace.cloud.databricks.com")
    print("   Settings → User Settings → Access tokens")
    print("\n❌ Wrong: Account-level token")
    print("   https://accounts.cloud.databricks.com")
    print("\nWorkspace tokens inherit your user permissions.")
    print("Account tokens may have different scopes.")


def main():
    """Run all checks"""
    print("\n🩺 Databricks Permissions Diagnostic Tool")
    print("=" * 70)
    
    # Step 1: Basic auth
    if not check_basic_auth():
        print("\n❌ Basic authentication failed. Fix this first.")
        provide_fix_instructions()
        sys.exit(1)
    
    # Step 2: Model Registry
    registry_ok = check_model_registry_access()
    
    # Step 3: Specific model
    if registry_ok:
        check_specific_model()
    
    # Summary
    if not registry_ok:
        print("\n" + "=" * 70)
        print("❌ DIAGNOSIS: PAT Token Permission Issue")
        print("=" * 70)
        provide_fix_instructions()
        sys.exit(1)
    else:
        print("\n" + "=" * 70)
        print("✅ All permission checks passed!")
        print("=" * 70)
        print("\nYour authentication is working correctly.")
        print("You should be able to run the model comparison pipeline.")


if __name__ == '__main__':
    main()
