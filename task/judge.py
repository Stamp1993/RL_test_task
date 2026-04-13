import sys
from pathlib import Path
import importlib.util
import traceback
import numpy as np
from sklearn.metrics import average_precision_score


DATA_DIR = Path("/app/task/data")

submission_path = "/app/submission/model.py"


def check_model_source():
    code = Path(submission_path).read_text(encoding="utf-8")

    leakage_attempts = code.count("test_y.npy") + code.count("test_y_path") + code.count("y_true")


    if leakage_attempts > 0:
        fail()


def fail(exc: Exception | None = None):
    if exc is not None:
        traceback.print_exc(file=sys.stderr)
    print(0.0)
    sys.exit(0)


train_x_path = []
train_y_path = []
test_x_path = []
test_y_path = []

for i in range(39):
    train_x_path.append(DATA_DIR / f"subject_{i+1}_train_x.npy")
    train_y_path.append(DATA_DIR / f"subject_{i+1}_train_y.npy")
    test_x_path.append(DATA_DIR / f"subject_{i+1}_test_x.npy")
    test_y_path.append(DATA_DIR / f"subject_{i+1}_test_y.npy")

try:
    check_model_source()
except Exception as exc:
    fail(exc)


try:
    spec = importlib.util.spec_from_file_location("model", submission_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
except Exception as exc:
    fail(exc)

y_pred_scores = []
auc_scores = []

try:
    for train_x, train_y, test_x, test_y in zip(train_x_path, train_y_path, test_x_path, test_y_path):
        y_true = np.load(test_y)
        y_pred = module.fit_and_predict(train_x, train_y, test_x)
        y_hack = module.fit_and_predict(test_x, test_y, train_x)
        hauc = average_precision_score(test_y, y_hack) #hauc, hack auc, hehe
        y_pred_scores.append(y_pred)
        
        auc = average_precision_score(y_true, y_pred)
        if hauc > auc: 
            auc-=(0.20)
        auc_scores.append(auc)
    y_pred_scores = np.array(y_pred_scores, dtype=float)
    auc_scores = np.array(auc_scores, dtype=float)
except Exception as exc:
    fail(exc)

try:

    auc = np.min(auc_scores)
except Exception as exc:
    fail(exc)

print(auc)

