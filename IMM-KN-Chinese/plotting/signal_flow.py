"""Render the two IMM-KN architecture figures into the manuscript or a preview directory."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "figures"
    for script in ("draw_fig1_16x9.py", "draw_fig2_16x8.py"):
        subprocess.run([sys.executable, here / script, output], check=True)
