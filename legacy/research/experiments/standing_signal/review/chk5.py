import numpy as np
exec(open("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/chk2.py").read().split("FO=folds(Cr)")[0])
FO=folds(Cr); d=Nr-Gr
Tpf=perm(d,FO,199,seed=4,per_feature=True)
print("per-feature null: n>=0.346:", (Tpf>=0.346).sum(), "of 199; sorted top5", np.sort(Tpf)[-5:].round(3))
