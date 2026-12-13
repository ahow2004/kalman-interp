"""Kept so `python analyze.py ...` still works. The code lives in src/kalmanterp/analysis.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from kalmanterp.analysis import *          # noqa: F401,F403
from kalmanterp.analysis import main

if __name__ == "__main__":
    main()
