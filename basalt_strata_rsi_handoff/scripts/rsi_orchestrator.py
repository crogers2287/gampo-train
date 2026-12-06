#!/usr/bin/env python3
"""Handoff entry point for the repository's nightly orchestrator."""
from pathlib import Path
import runpy
import sys

scripts = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(scripts))
runpy.run_path(str(scripts / "rsi_orchestrator.py"), run_name="__main__")
