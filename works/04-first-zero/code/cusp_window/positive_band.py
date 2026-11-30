"""Load shared rational interval helpers."""
import importlib.util
from pathlib import Path

PROBE = Path(__file__).resolve().parent.parent / "weak_probe"
spec = importlib.util.spec_from_file_location("fixed_probe", PROBE / "certify.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
