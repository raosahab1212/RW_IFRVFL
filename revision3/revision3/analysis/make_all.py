"""Writes every table and figure of the paper. python make_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script, folder in (("make_tables.py", "tables"), ("make_text_tables.py", "tables"), ("make_architecture.py", "figures"), ("make_figures.py", "figures"), ("make_figures_stats.py", "figures")):
    subprocess.run([sys.executable, str(HERE/script), str(HERE.parent/folder)], check=True)
