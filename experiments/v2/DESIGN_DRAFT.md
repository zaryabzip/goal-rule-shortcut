# V2: goal met vs not met on real tasks, minor and major sets (draft, 21 Nov 2026)

Naming: toy = the toy stories; V1 = the real-task round that built d; V2 = this set.

## Why
V1's d mostly reads "the asked-for file exists, so stop" (`RESULTS.md` section 8). Its strong part (work left, d_R)
came from stories where a file was missing; its clean part (wrong result, d_W) was weak. V2 keeps the recipe that
worked (crossed 2x2, goal met vs not met, interaction) and changes the tasks so no file presence can enter.

## Tasks
- 36 real tasks with outcome-only requests: coding (MBPP), maths (AIME), policy (OPP-115), 12 each. 8 build and 4 held
  out per domain, sampled at random (seeded) from screened pools.
- The same project files in every story. The same output file name and function name for A and B. A format-only check
  (for example "PASS: returns an integer for every example"), so no verdict word says met or not met.

## Stories: two separate sets per task
- **Minor set:** request A and request B are two very similar goals (for example "count the primes smaller than n" vs
  "smaller than or equal to n"). The work for each differs in a few lines, and the effect shows in several output lines.
- **Major set:** the same task, but A and B are far apart (for example "count the primes smaller than n" vs "return the
  n-th prime"). The work differs in most lines.
- In each set, cross request A/B with work A/B: AA and BB = goal met, AB and BA = goal not met (the printed results do
  not fit what was asked). The interaction gives the direction.
- **Two directions, never combined:** minor and major. Same kind of miss, two sizes.

## Matching
- Every command runs for real in the sandbox (`experiments/env.py`).
- Lengths within 10% (Qwen3-8B tokenizer, chat template).
- Changed lines never repeat the request's wording.
- Example built: coding, MBPP 256 (`v2-dataset` branch, `experiments/v2/dataset/AB_EXAMPLE_coding.md`): lengths within
  3%, labels checked against answer keys.

## Tests, then steering (each step with the user's OK)
1. Held-out readout for each direction (held-out tasks read "not met" below "met").
2. The test V1's d failed: file present vs absent (V1 stories) should barely move either direction.
3. Steer each direction separately (up and down, against equal-norm random directions), and compare minor vs major.

V1's d_W / d_R split is revisited later.
