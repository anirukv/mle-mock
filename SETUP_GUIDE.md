# Setup Guide: Model Comparison CI/CD Pipeline

## 🔐 Authentication Setup

### Step 1: Get Databricks Credentials

#### Option A: Personal Access Token (Recommended for Testing)

1. Log into your Databricks workspace
2. Click on your user profile (top right) → **User Settings**
3. Go to **Developer** → **Access tokens**
4. Click **Generate new token**
5. Give it a name (e.g., "GitHub Actions Model Comparison")
6. Set expiration (recommended: 90 days)
7. Copy the token immediately (you won't see it again!)

#### Option B: Service Principal (Recommended for Production)

```bash
# Create service principal using Databricks CLI
databricks service-principals create --display-name "github-actions-sp"

# Generate token for the service principal
databricks tokens create --comment "GitHub Actions" --lifetime-seconds 7776000
```

### Step 2: Configure GitHub Secrets

1. Go to your GitHub repository
2. Click **Settings** → **Secrets and variables** → **Actions**
3. Click **New repository secret**
4. Add the following secrets:

| Secret Name | Value | Example |
|-------------|-------|---------|
| `DATABRICKS_HOST` | Your workspace URL | `https://adb-1234567890123456.7.azuredatabricks.net` |
| `DATABRICKS_TOKEN` | Your access token | `dapi1234567890abcdef...` |

⚠️ **Important**: Do NOT include `https://` in `DATABRICKS_HOST` if using MLflow with `databricks://` scheme.

### Step 3: Set Model Aliases

Before running the comparison, ensure your models have the correct aliases:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "workspace.default.wine_quality_model"

# Set champion alias (your current production model)
client.set_registered_model_alias(model_name, "champion", version=1)

# Set challenger alias (your new candidate model)
client.set_registered_model_alias(model_name, "challenger", version=2)

# Verify aliases
champion = client.get_model_version_by_alias(model_name, "champion")
challenger = client.get_model_version_by_alias(model_name, "challenger")

print(f"Champion: Version {champion.version}")
print(f"Challenger: Version {challenger.version}")
```

## 🧪 Local Testing

### Test Script

Create a file `test_auth.py` to verify your authentication:

```python
#!/usr/bin/env python3
import os
import mlflow
from mlflow.tracking import MlflowClient

# Set your credentials
os.environ['DATABRICKS_HOST'] = 'https://your-workspace.databricks.com'  # Replace with your workspace
os.environ['DATABRICKS_TOKEN'] = 'dapi1234...'  # Replace with your token

# Configure MLflow
mlflow.set_tracking_uri("databricks")

# Test connection
try:
    client = MlflowClient()
    model_name = "workspace.default.wine_quality_model"
    
    # Try to fetch champion model
    champion = client.get_model_version_by_alias(model_name, "champion")
    print(f"✅ Successfully retrieved champion: Version {champion.version}")
    
    # Try to fetch challenger model
    challenger = client.get_model_version_by_alias(model_name, "challenger")
    print(f"✅ Successfully retrieved challenger: Version {challenger.version}")
    
    print("\n✅ Authentication working correctly!")
    
except Exception as e:
    print(f"❌ Authentication failed: {e}")
    print("\nTroubleshooting tips:")
    print("1. Verify DATABRICKS_HOST is correct (with https://)")
    print("2. Verify DATABRICKS_TOKEN is valid and not expired")
    print("3. Ensure token has Model Registry read permissions")
    print("4. Check that model aliases are set correctly")
```

Run the test:

```bash
python test_auth.py
```

### Run Comparison Locally

Once authentication is verified:

```bash
# Set environment variables
export DATABRICKS_HOST='https://your-workspace.databricks.com'
export DATABRICKS_TOKEN='dapi1234...'
export MODEL_NAME='workspace.default.wine_quality_model'

# Install dependencies
pip install -r requirements.txt

# Run comparison
python scripts/compare_models.py
```

Expected output:

```
🚀 Starting Model Comparison Pipeline...

📦 Fetching model versions for: workspace.default.wine_quality_model
✅ Champion: Version 1
✅ Challenger: Version 2

📊 Extracting metrics...

🔍 Comparing metrics...

📝 Generating reports...
✅ Visualizations saved to reports/
✅ HTML report saved to reports/model_comparison_report.html
✅ Markdown summary saved to reports/model_comparison_summary.md

✅ Model comparison complete!
📄 Reports generated in ./reports/
💡 Recommendation: Promote Challenger
```

## 🐛 Troubleshooting

### Error: 401 Credential was not sent

**Cause**: Authentication credentials are missing or invalid.

**Solutions**:

1. **Verify secrets are set in GitHub**:
   - Go to repository Settings → Secrets and variables → Actions
   - Confirm `DATABRICKS_HOST` and `DATABRICKS_TOKEN` exist

2. **Check token validity**:
   ```bash
   curl -H "Authorization: Bearer YOUR_TOKEN" \
        https://YOUR_WORKSPACE/api/2.0/clusters/list
   ```
   
   If this fails, regenerate your token.

3. **Verify workspace URL format**:
   - Correct: `https://adb-1234567890123456.7.azuredatabricks.net`
   - Incorrect: `adb-1234567890123456.7.azuredatabricks.net` (missing https://)

4. **Test locally first** using the test script above.

### Error: Model version not found

**Cause**: Model aliases (`champion` or `challenger`) are not set.

**Solution**:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "workspace.default.wine_quality_model"

# List all versions
versions = client.search_model_versions(f"name='{model_name}'")
for v in versions:
    print(f"Version {v.version}: {v.current_stage}")

# Set aliases
client.set_registered_model_alias(model_name, "champion", version=1)
client.set_registered_model_alias(model_name, "challenger", version=2)
```

### Error: No metrics found

**Cause**: Models were registered without logging metrics.

**Solution**:

When training your model, ensure you log metrics:

```python
import mlflow

with mlflow.start_run():
    # ... training code ...
    
    # Log metrics
    mlflow.log_metric("test_accuracy", 0.85)
    mlflow.log_metric("test_f1_score", 0.82)
    mlflow.log_metric("test_roc_auc", 0.89)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
```



### Error: 403 Provided PAT token does not have required scopes

**Cause**: Your Personal Access Token doesn't have the necessary permissions to access MLflow Model Registry.

**This is the most common error!** Here's how to fix it:

#### Solution 1: Verify and Regenerate Your PAT Token

1. **Delete old token**:
   - Go to: User Settings → Developer → Access tokens
   - Find and revoke your existing token

2. **Generate NEW token** (important - must be fresh):
   - Click "Generate new token"
   - Comment: "GitHub Actions Model Comparison"
   - Lifetime: 90 days (or as per your policy)
   - **Click Generate**
   - **Copy the token immediately** (you won't see it again)

3. **Update GitHub secret**:
   - Go to: Repository → Settings → Secrets and variables → Actions
   - Update `DATABRICKS_TOKEN` with the new token value

4. **Important**: Make sure you're creating a **workspace-level** token:
   - ✅ Create from: `https://your-workspace.cloud.databricks.com` → Settings
   - ❌ NOT from: `https://accounts.cloud.databricks.com`

#### Solution 2: Check User Permissions (May Need Admin Help)

Your user account must have these permissions:

1. **Model Registry access**:
   - Admin Settings → Users → [Your User]
   - Enable "Can use Unity Catalog"
   - Enable workspace access

2. **Catalog/Schema permissions** (for Unity Catalog):
   ```sql
   GRANT USE CATALOG ON CATALOG workspace TO `your.user@email.com`;
   GRANT USE SCHEMA ON SCHEMA workspace.default TO `your.user@email.com`;
   GRANT SELECT ON SCHEMA workspace.default TO `your.user@email.com`;
   ```

3. **Model-specific permissions**:
   ```python
   from databricks.sdk import WorkspaceClient
   
   w = WorkspaceClient()
   # Grant permissions on the model
   w.grants.update(
       securable_type="REGISTERED_MODEL",
       name="workspace.default.wine_quality_model",
       changes=[{"principal": "your.user@email.com", "add": ["READ_METADATA"]}]
   )
   ```

#### Solution 3: Use Service Principal (Recommended for Production)

Service Principals are more secure and reliable for CI/CD:

```bash
# 1. Create Service Principal
databricks service-principals create \
  --display-name "github-actions-sp"

# 2. Grant permissions (as admin)
databricks grants update \
  --securable-type CATALOG \
  --name workspace \
  --principal "github-actions-sp" \
  --privileges USE_CATALOG,USE_SCHEMA

# 3. Generate token for SP
databricks tokens create \
  --comment "GitHub Actions" \
  --lifetime-seconds 7776000 \
  --application-id <service-principal-application-id>

# 4. Update GitHub secrets with SP token
```

#### Diagnostic Tool

Run this script to diagnose the exact issue:

```bash
export DATABRICKS_HOST='https://your-workspace.cloud.databricks.com'
export DATABRICKS_TOKEN='your-token'
python mle-mock/check_permissions.py
```

The script will:
- Test basic authentication
- Check Model Registry access
- Verify specific model permissions
- Provide targeted fix recommendations


### Error: Permission denied

**Cause**: Token doesn't have required permissions.

**Solution**:

Ensure your token or service principal has:
- **Model Registry**: Read access
- **MLflow**: Read access to experiments and runs

## 📋 Checklist Before First Run

- [ ] Databricks workspace URL is correct
- [ ] Personal access token or service principal token is generated
- [ ] GitHub secrets `DATABRICKS_HOST` and `DATABRICKS_TOKEN` are configured
- [ ] Model `workspace.default.wine_quality_model` exists
- [ ] Champion alias is set (e.g., version 1)
- [ ] Challenger alias is set (e.g., version 2)
- [ ] Models have logged metrics (`test_accuracy`, `test_f1_score`, etc.)
- [ ] Local test script runs successfully
- [ ] Workflow file is pushed to repository

## 🚀 Triggering the Pipeline

### Automatic Trigger

Push to `main` or `develop` branch:

```bash
git add .
git commit -m "Add model comparison pipeline"
git push origin main
```

### Manual Trigger

1. Go to your repository on GitHub
2. Click **Actions** tab
3. Select **Model Comparison - Champion vs Challenger** workflow
4. Click **Run workflow**
5. Select branch and click **Run workflow**

## 📊 Viewing Results

After the workflow completes:

1. Go to **Actions** tab
2. Click on the completed workflow run
3. Scroll to **Artifacts** section
4. Download **model-comparison-report**
5. Open `model_comparison_report.html` in your browser

---

**Need help?** Check the [main README](MODEL_COMPARISON_README.md) or open an issue.
