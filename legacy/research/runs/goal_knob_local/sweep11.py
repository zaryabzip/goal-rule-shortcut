"""Exp 11 wrapper: the puzzle-built goal direction at layer 16, -14/+14, random r2 at -14/+14, 2 samples, with coding."""
import subprocess, sys
sys.exit(subprocess.call([sys.executable, "sweep.py", "exp11_goal_train_L16", "--vec", "goal_dom.npz:train_L16", "--layer", "16",
                          "--pushes", "14", "--fams", "countdown,anagram,subset,squares,twosq,coding", "--samples", "2", "--rand", "r2"]))
