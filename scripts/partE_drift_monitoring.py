
from pathlib import Path
import sys

# Find the project root directory
ROOT = Path(__file__).resolve().parents[1]

# Make project modules available
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the existing Part E drift detection function
from mlops.drift import main


if __name__ == "__main__":
    print("=" * 60)
    print("PART E - DRIFT MONITORING")
    print("=" * 60)

    main()
