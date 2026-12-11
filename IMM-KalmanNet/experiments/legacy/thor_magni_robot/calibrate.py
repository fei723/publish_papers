"""Same validation-only grid as THOR; robot data only, no holdout tuning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from thor import calibrate
from thor_magni_robot.dataset import load_dataset
calibrate.load_dataset=load_dataset
if __name__=='__main__':calibrate.main()
