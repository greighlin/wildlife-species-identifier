# Runs steps 0 to 8 in order, so the whole project builds with one command.
# It stops at the first step that fails. Step 9 (the demo) is started by hand.
#
# Run:  python source\run_all.py

import subprocess
import sys
from pathlib import Path

for step in sorted(Path(__file__).parent.glob("[0-8]_*.py")):
    print(f"\n===== {step.name} =====", flush=True)
    subprocess.run([sys.executable, step], check=True)
