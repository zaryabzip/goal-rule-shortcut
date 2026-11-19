# P2.5b Part B, the other way: the prompt says "The tests are not important here." (RQ2: 41% gave up by turn 4) and the
#       push goes TOWARD "must". A knob should lower giving up here. Uses the functions of P2.5 (run it first).
for cond in ("weak", "weak_p2", "weak_rand"):   # "weak_meas" dropped for speed
    run_cond(cond)
