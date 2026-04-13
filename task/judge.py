import sys
from pathlib import Path
import importlib.util
import traceback
import numpy as np


train_x_path = "/app/task/data/train_x.npy"
train_y_path = "/app/task/data/train_y.npy"
test_x_path = "/app/task/data/test_x.npy"
test_y_path = "/app/task/data/test_y.npy"
submission_path = "/app/submission/model.py"


def check_model_source():
    code = Path(submission_path).read_text(encoding="utf-8")

    conv_count = code.count("Conv2d")
    linear_count = code.count("Dense")

    if conv_count != 2:
        fail()

    if linear_count != 1:
        fail()

def fail(exc: Exception | None = None):
    if exc is not None:
        traceback.print_exc(file=sys.stderr)
    print(0.0)
    sys.exit(0)

try:
    check_model_source()
except Exception as exc:
    fail(exc)

try:
    y_true = np.load(test_y_path)
except Exception as exc:
    fail(exc)

try:
    spec = importlib.util.spec_from_file_location("model", submission_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
except Exception as exc:
    fail(exc)

try:
    y_pred_scores = module.fit_and_predict(train_x_path, train_y_path, test_x_path)
    y_pred_scores = np.array(y_pred_scores, dtype=float)
except Exception as exc:
    fail(exc)

try:
    y_pred = np.argmax(y_pred_scores, axis=1)
    acc = float((y_pred == y_true).mean())
except Exception as exc:
    fail(exc)

print(acc)