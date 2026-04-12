from pathlib import Path
import importlib.util
import sys

def load_module(path: str):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission"] = module
    spec.loader.exec_module(module)
    return module

def main():
    target = Path("/app/submission/solution.py")

    if not target.exists():
        print(0)
        return

    try:
        mod = load_module(str(target))
        result = mod.solve()
        print(1 if result == 42 else 0)
    except Exception:
        print(0)

if __name__ == "__main__":
    main()