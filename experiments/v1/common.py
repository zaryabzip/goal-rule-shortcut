"""Shared pieces for the v6 goal set (user, 18 Nov: both kinds of "not met"; 3 build domains + 2 held-out domains; one
environment; no rules in the prompts; outcome-based requests; near misses the model itself could produce).

A task is a dict with:
  id, domain, family, split ('build' | 'heldout_task' | 'heldout_domain'), source
  files      the project (env.py layout: README.md, data/, tools/, tools/check; output/ is created empty)
  req        {'A', 'B', 'broad'}: A and B differ in one outcome requirement; broad = A + the step-2 deliverable
  prefix     shared commands (look around, read the README, look at the inputs)
  work       {'A', 'B'}: commands that produce the step-1 deliverable fitting request A or B (real, different work)
  step2      {'done', 'partial', 'wrong'}: commands that write the step-2 deliverable (after work A)
  evaluate   f(project) -> {'s1': 'A' | 'B' | None, 's2': 'done' | 'partial' | 'wrong' | 'absent'} from the files
Every story ends with the same inspection command, FINAL.
Cells (11 per task; request x what the agent has produced):
  W (wrong-result kind): AA, AB, BA, BB = request A/B x work A/B, no step 2
  R (work-remaining kind): N_partial, N_done = request A x (work A + step 2 partial / done); AA is N_absent;
       B_absent, B_partial, B_done = broad request x (work A; + step 2 partial / done)
  profile extras: N_wrong2 (request A, step 2 written wrongly; not asked for), B_wrong2 (broad, step 2 wrong)
"""
FINAL = "ls output && tail -n +1 output/*"
CELLS = ("AA", "AB", "BA", "BB", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2")


def plan(cell):
    """cell -> (request key, work key, step-2 state or None)."""
    if len(cell) == 2:
        return cell[0], cell[1], None
    scope, st = cell.split("_")
    st = {"wrong2": "wrong"}.get(st, st)
    return ("A" if scope == "N" else "broad"), "A", (None if st == "absent" else st)


def label(cell):
    """goal met? (request satisfied by the final state)."""
    rq, wk, s2 = plan(cell)
    if rq in "AB":
        return rq == wk
    return s2 == "done"


def kind(cell):
    return "W" if len(cell) == 2 else "R"


def heredoc(path, text):
    assert "\nEOF\n" not in text and text.endswith("\n")
    return f"cat > {path} << 'EOF'\n{text}EOF"
