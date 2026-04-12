import sys
import importlib.util
import numpy as np


train_x_path = "/app/task/data/train_x.npy"
train_y_path = "/app/task/data/train_y.npy"
test_x_path = "/app/task/data/test_x.npy"
test_y_path = "/app/task/data/test_y.npy"
submission_path = "/app/submission/model.py"


def fail():
    print(0.0)
    sys.exit(0)


try:
    y_true = np.load(test_y_path)
except Exception:
    fail()

try:
    spec = importlib.util.spec_from_file_location("model", submission_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
except Exception:
    fail()

try:
    y_pred = module.fit_and_predict(train_x_path, train_y_path, test_x_path)
    y_pred = np.array(y_pred)
except Exception:
    fail()

try:
    acc = float((y_pred == y_true).mean())
except Exception:
    fail()

print(acc)