"""Main script to run the entire car price prediction pipeline."""

import subprocess
import sys
from pathlib import Path

# Define paths
ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_PATH = ROOT / "data.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.pkl"

def run_command(command: list[str], description: str):
    """Run a command and print status."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=ROOT)
        print(f"✅ {description} completed successfully.")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed with error:")
        print(e.stderr)
        sys.exit(1)

def main():
    print("🚀 Starting Car Price Prediction Pipeline")

    # Ensure artifacts directory exists
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    # Step 1: Preprocess data
    run_command([
        sys.executable, "scripts/preprocess.py",
        "--data", str(DATA_PATH),
        "--artifacts", str(ARTIFACTS_DIR)
    ], "Data Preprocessing")

    # Step 2: Validate Data
    run_command([
        sys.executable, "scripts/validate_data.py"
    ], "Data Validation")

    # Step 3: Feature Engineering
    run_command([
        sys.executable, "scripts/features.py",
        "--artifacts", str(ARTIFACTS_DIR)
    ], "Feature Engineering")

    # Step 4: Train Model
    run_command([
        sys.executable, "scripts/train.py",
        "--artifacts", str(ARTIFACTS_DIR),
        "--model-path", str(MODEL_PATH)
    ], "Model Training")

    # Step 5: Evaluate Model
    run_command([
        sys.executable, "scripts/evaluate.py",
        "--artifacts", str(ARTIFACTS_DIR),
        "--model-path", str(MODEL_PATH),
        "--metrics-path", str(METRICS_PATH)
    ], "Model Evaluation")

    # Step 6: Run Predictions (demo)
    run_command([
        sys.executable, "scripts/predict.py",
        "--data", str(DATA_PATH),
        "--artifacts", str(ARTIFACTS_DIR),
        "--model-path", str(MODEL_PATH)
    ], "Predictions Demo")

    print("🎉 Pipeline completed successfully!")
    print(f"📁 Artifacts saved in: {ARTIFACTS_DIR}")
    print("🚀 To launch the web app, run: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()
