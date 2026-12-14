import sys
from pathlib import Path
import run_mpc_depression_paper as baseline

if __name__ == "__main__":
    if not any(arg == "--out" or arg.startswith("--out=") for arg in sys.argv[1:]):
        sys.argv.extend(["--out", str(Path(__file__).with_name("paper_results"))])
    baseline.main()
