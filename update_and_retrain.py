import subprocess
import sys
import os

BASE = os.path.dirname(__file__)


def run(script, label):
    print(f"\n[{label}]")
    result = subprocess.run([sys.executable, os.path.join(BASE, script)])
    if result.returncode != 0:
        print(f"Error in {script}. Stopping.")
        sys.exit(1)


if __name__ == "__main__":
    print("MLB Predictor — Weekly Update\n")
    run("01_fetch_training_data.py", "1/3  Fetching game data")
    run("02_add_form.py",            "2/3  Calculating team form")
    run("03_train_model.py",         "3/3  Retraining model")
    print("\nDone. Run 04_predict_today.py for today's predictions.")
