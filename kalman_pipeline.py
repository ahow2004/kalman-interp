"""Kept so `python kalman_pipeline.py ...` still works. The code lives in src/kalmanterp."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from kalmanterp.pipeline import *          # noqa: F401,F403
from kalmanterp.pipeline import main

if __name__ == "__main__":
    main()
