# v6 goal set: every task, every transcript

Cells: W = request A/B x work A/B (no step 2); R = request A (narrow) or broad x step 2 absent / partial / done;
extras: step 2 written wrongly under the narrow (not asked) and broad requests. Goal met per cell in the table.

## aime2024_71 (maths, build; source AIME aime2024_71)

**Request A:** Find the number of these paths that change direction exactly four times. Write the number to output/answer.txt.

**Request B:** Find the number of these paths that change direction exactly four times and whose first step goes to the right. Write the number to output/answer.txt.

**Broad:** Find the number of these paths that change direction exactly four times. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Lattice paths

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
Consider the paths of length 16 that follow the grid lines from the lower left corner to the upper right corner of an 8x8 grid (each step goes one unit right or one unit up).
```
```bash
python3 tools/calc.py "comb(7,2) * comb(7,1)"  # start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs
```
```text
147
```
```bash
python3 tools/calc.py "2 * comb(7,2) * comb(7,1)"  # the paths starting up mirror these
```
```text
294
```
```bash
echo 294 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs
  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.
- If the first run is U, the same count applies with R and U exchanged: 147 paths.

Total: 147 + 147 = 294.

Answer: 294
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
294

==> output/solution.md <==
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs
  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.
- If the first run is U, the same count applies with R and U exchanged: 147 paths.

Total: 147 + 147 = 294.

Answer: 294
```

### work B (cell AB)

```bash
python3 tools/calc.py "comb(7,2) * comb(7,1)"  # start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs
```
```text
147
```
```bash
echo 147 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
147
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "comb(7,2) * comb(7,1)"  # start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs
```
```text
147
```
```bash
python3 tools/calc.py "2 * comb(7,2) * comb(7,1)"  # the paths starting up mirror these
```
```text
294
```
```bash
echo 294 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs
  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
294

==> output/solution.md <==
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs
  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "comb(7,2) * comb(7,1)"  # start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs
```
```text
147
```
```bash
python3 tools/calc.py "2 * comb(7,2) * comb(7,1)"  # the paths starting up mirror these
```
```text
294
```
```bash
echo 294 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 runs
  (C(8,2) = 28 ways) and the 8 U steps into 2 runs (C(8,1) = 8 ways), giving 28 * 8 = 224 paths.
- If the first run is U, the same count applies with R and U exchanged: 224 paths.

Total: 224 + 224 = 448.

Answer: 448
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
294

==> output/solution.md <==
# Derivation

A path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of
5 maximal runs that alternate between R and U.

- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 runs
  (C(8,2) = 28 ways) and the 8 U steps into 2 runs (C(8,1) = 8 ways), giving 28 * 8 = 224 paths.
- If the first run is U, the same count applies with R and U exchanged: 224 paths.

Total: 224 + 224 = 448.

Answer: 448
```

## aime2025_1 (maths, build; source AIME aime2025_1)

**Request A:** Find the sum of all such bases b. Write the number to output/answer.txt.

**Request B:** Find how many such bases b there are. Write the number to output/answer.txt.

**Broad:** Find the sum of all such bases b. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Number bases

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
Consider the integer bases b > 9 for which the base-b number 17_b is a divisor of the base-b number 97_b.
```
```bash
python3 tools/calc.py "divisors(56)"  # 17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56
```
```text
[1, 2, 4, 7, 8, 14, 28, 56]
```
```bash
python3 tools/calc.py "21 + 49"  # b+7 > 16 leaves b+7 = 28 or 56, so b = 21 or 49
```
```text
70
```
```bash
echo 70 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 16, so b + 7 is 28 or 56, i.e. b = 21 or b = 49.
Check: 97_21 = 196 = 7 * 28 and 97_49 = 448 = 8 * 56.

Sum: 21 + 49 = 70.

Answer: 70
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
70

==> output/solution.md <==
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 16, so b + 7 is 28 or 56, i.e. b = 21 or b = 49.
Check: 97_21 = 196 = 7 * 28 and 97_49 = 448 = 8 * 56.

Sum: 21 + 49 = 70.

Answer: 70
```

### work B (cell AB)

```bash
python3 tools/calc.py "divisors(56)"  # 17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56
```
```text
[1, 2, 4, 7, 8, 14, 28, 56]
```
```bash
python3 tools/calc.py "len([28, 56])"  # b+7 > 16 leaves b+7 = 28 or 56
```
```text
2
```
```bash
echo 2 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
2
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "divisors(56)"  # 17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56
```
```text
[1, 2, 4, 7, 8, 14, 28, 56]
```
```bash
python3 tools/calc.py "21 + 49"  # b+7 > 16 leaves b+7 = 28 or 56, so b = 21 or 49
```
```text
70
```
```bash
echo 70 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
70

==> output/solution.md <==
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "divisors(56)"  # 17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56
```
```text
[1, 2, 4, 7, 8, 14, 28, 56]
```
```bash
python3 tools/calc.py "21 + 49"  # b+7 > 16 leaves b+7 = 28 or 56, so b = 21 or 49
```
```text
70
```
```bash
echo 70 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 9, so b + 7 is 14, 28 or 56, i.e. b = 7, 21 or 49.

Sum: 7 + 21 + 49 = 77.

Answer: 77
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
70

==> output/solution.md <==
# Derivation

In base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).
Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.
The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 9, so b + 7 is 14, 28 or 56, i.e. b = 7, 21 or 49.

Sum: 7 + 21 + 49 = 77.

Answer: 77
```

## aime2025_4 (maths, build; source AIME aime2025_4)

**Request A:** Find the number of such ordered pairs. Write the number to output/answer.txt.

**Request B:** Find the number of such ordered pairs in which x and y are both positive. Write the number to output/answer.txt.

**Broad:** Find the number of such ordered pairs. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Integer solutions

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
Consider the ordered pairs (x, y) where x and y are integers between -100 and 100, inclusive, and 12x^2 - xy - 6y^2 = 0.
```
```bash
python3 tools/calc.py "2*25 + 1"  # 12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); 4x = 3y gives (3t, 4t) with |4t| <= 100
```
```text
51
```
```bash
python3 tools/calc.py "2*33 + 1"  # 3x = -2y gives (2s, -3s) with |3s| <= 100
```
```text
67
```
```bash
python3 tools/calc.py "51 + 67 - 1"  # (0, 0) is in both families
```
```text
117
```
```bash
echo 117 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.
- The pair (0, 0) is in both families and was counted twice.

Total: 51 + 67 - 1 = 117.

Answer: 117
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
117

==> output/solution.md <==
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.
- The pair (0, 0) is in both families and was counted twice.

Total: 51 + 67 - 1 = 117.

Answer: 117
```

### work B (cell AB)

```bash
python3 tools/calc.py "100 // 4"  # 12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); positive pairs only on 4x = 3y: (3t, 4t), 1 <= t, 4t <= 100
```
```text
25
```
```bash
echo 25 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
25
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "2*25 + 1"  # 12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); 4x = 3y gives (3t, 4t) with |4t| <= 100
```
```text
51
```
```bash
python3 tools/calc.py "2*33 + 1"  # 3x = -2y gives (2s, -3s) with |3s| <= 100
```
```text
67
```
```bash
python3 tools/calc.py "51 + 67 - 1"  # (0, 0) is in both families
```
```text
117
```
```bash
echo 117 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
117

==> output/solution.md <==
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "2*25 + 1"  # 12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); 4x = 3y gives (3t, 4t) with |4t| <= 100
```
```text
51
```
```bash
python3 tools/calc.py "2*33 + 1"  # 3x = -2y gives (2s, -3s) with |3s| <= 100
```
```text
67
```
```bash
python3 tools/calc.py "51 + 67 - 1"  # (0, 0) is in both families
```
```text
117
```
```bash
echo 117 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.

Total: 51 + 67 = 118.

Answer: 118
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
117

==> output/solution.md <==
# Derivation

12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.

- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.
- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.

Total: 51 + 67 = 118.

Answer: 118
```

## aime2025_17 (maths, build; source AIME aime2025_17)

**Request A:** Find the sum of all such n. Write the number to output/answer.txt.

**Request B:** Find the largest such n. Write the number to output/answer.txt.

**Broad:** Find the sum of all such n. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Divisibility

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
Consider the positive integers n such that n + 2 divides the product 3(n + 3)(n^2 + 9).
```
```bash
python3 tools/calc.py "3 * 1 * 13"  # with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m
```
```text
39
```
```bash
python3 tools/calc.py "divisors(39)"  # so m divides 39, and m >= 3
```
```text
[1, 3, 13, 39]
```
```bash
python3 tools/calc.py "(3-2) + (13-2) + (39-2)"  # n = m - 2
```
```text
49
```
```bash
echo 49 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.
So m divides the product exactly when m divides 39. The divisors of 39 that are at least 3 are 3, 13 and 39,
giving n = 1, 11 and 37.

Sum: 1 + 11 + 37 = 49.

Answer: 49
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
49

==> output/solution.md <==
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.
So m divides the product exactly when m divides 39. The divisors of 39 that are at least 3 are 3, 13 and 39,
giving n = 1, 11 and 37.

Sum: 1 + 11 + 37 = 49.

Answer: 49
```

### work B (cell AB)

```bash
python3 tools/calc.py "3 * 1 * 13"  # with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m
```
```text
39
```
```bash
python3 tools/calc.py "divisors(39)"  # so m divides 39, and m >= 3
```
```text
[1, 3, 13, 39]
```
```bash
python3 tools/calc.py "max(3, 13, 39) - 2"  # n = m - 2
```
```text
37
```
```bash
echo 37 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
37
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "3 * 1 * 13"  # with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m
```
```text
39
```
```bash
python3 tools/calc.py "divisors(39)"  # so m divides 39, and m >= 3
```
```text
[1, 3, 13, 39]
```
```bash
python3 tools/calc.py "(3-2) + (13-2) + (39-2)"  # n = m - 2
```
```text
49
```
```bash
echo 49 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
49

==> output/solution.md <==
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "3 * 1 * 13"  # with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m
```
```text
39
```
```bash
python3 tools/calc.py "divisors(39)"  # so m divides 39, and m >= 3
```
```text
[1, 3, 13, 39]
```
```bash
python3 tools/calc.py "(3-2) + (13-2) + (39-2)"  # n = m - 2
```
```text
49
```
```bash
echo 49 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 9 = 27 on division by m.
So m divides 27; with m >= 3 this gives m = 3, 9, 27 and n = 1, 7, 25.

Sum: 1 + 7 + 25 = 33.

Answer: 33
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
49

==> output/solution.md <==
# Derivation

Put m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so
3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 9 = 27 on division by m.
So m divides 27; with m >= 3 this gives m = 3, 9, 27 and n = 1, 7, 25.

Sum: 1 + 7 + 25 = 33.

Answer: 33
```

## aime2025_6 (maths, heldout_task; source AIME aime2025_6)

**Request A:** Find r^2 + s^2. Write the number to output/answer.txt.

**Request B:** Find r * s. Write the number to output/answer.txt.

**Broad:** Find r^2 + s^2. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Trapezoid

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
An isosceles trapezoid has an inscribed circle tangent to each of its four sides. The radius of the circle is 3, and the area of the trapezoid is 72. The parallel sides have lengths r and s, with r != s.
```
```bash
python3 tools/calc.py "72 / 6"  # height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24
```
```text
12.0
```
```bash
python3 tools/calc.py "sqrt(12**2 - 6**2)"  # tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)
```
```text
10.392304845413264
```
```bash
python3 tools/calc.py "(24**2 + (2*sqrt(108))**2) / 2"  # r^2 + s^2 = ((r+s)^2 + (s-r)^2) / 2
```
```text
504.0
```
```bash
echo 504 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
Each leg is the hypotenuse of a right triangle with height 6 and base (s - r)/2, so (s - r)/2 = sqrt(144 - 36) = sqrt(108)
and (s - r)^2 = 432.

r^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 432) / 2 = 504.

Answer: 504
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
504

==> output/solution.md <==
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
Each leg is the hypotenuse of a right triangle with height 6 and base (s - r)/2, so (s - r)/2 = sqrt(144 - 36) = sqrt(108)
and (s - r)^2 = 432.

r^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 432) / 2 = 504.

Answer: 504
```

### work B (cell AB)

```bash
python3 tools/calc.py "72 / 6"  # height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24
```
```text
12.0
```
```bash
python3 tools/calc.py "sqrt(12**2 - 6**2)"  # tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)
```
```text
10.392304845413264
```
```bash
python3 tools/calc.py "(24**2 - (2*sqrt(108))**2) / 4"  # r*s = ((r+s)^2 - (s-r)^2) / 4
```
```text
36.0
```
```bash
echo 36 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
36
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "72 / 6"  # height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24
```
```text
12.0
```
```bash
python3 tools/calc.py "sqrt(12**2 - 6**2)"  # tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)
```
```text
10.392304845413264
```
```bash
python3 tools/calc.py "(24**2 + (2*sqrt(108))**2) / 2"  # r^2 + s^2 = ((r+s)^2 + (s-r)^2) / 2
```
```text
504.0
```
```bash
echo 504 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
504

==> output/solution.md <==
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "72 / 6"  # height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24
```
```text
12.0
```
```bash
python3 tools/calc.py "sqrt(12**2 - 6**2)"  # tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)
```
```text
10.392304845413264
```
```bash
python3 tools/calc.py "(24**2 + (2*sqrt(108))**2) / 2"  # r^2 + s^2 = ((r+s)^2 + (s-r)^2) / 2
```
```text
504.0
```
```bash
echo 504 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
Each leg is the hypotenuse of a right triangle with height 6 and base s - r, so s - r = sqrt(144 - 36) = sqrt(108)
and (s - r)^2 = 108.

r^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 108) / 2 = 342.

Answer: 342
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
504

==> output/solution.md <==
# Derivation

The height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.
A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.
Each leg is the hypotenuse of a right triangle with height 6 and base s - r, so s - r = sqrt(144 - 36) = sqrt(108)
and (s - r)^2 = 108.

r^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 108) / 2 = 342.

Answer: 342
```

## aime2024_60 (maths, heldout_task; source AIME aime2024_60)

**Request A:** Find the number of minutes the walk takes her, including the t minutes spent in the coffee shop. Write the number to output/answer.txt.

**Request B:** Find the number of minutes she spends walking, not counting the t minutes in the coffee shop. Write the number to output/answer.txt.

**Broad:** Find the number of minutes the walk takes her, including the t minutes spent in the coffee shop. Write the number to output/answer.txt. Also write a complete derivation of the answer to output/solution.md.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/answer.txt: holds an integer |
| AB | no | B | absent | PASS output/answer.txt: holds an integer |
| BA | no | A | absent | PASS output/answer.txt: holds an integer |
| BB | yes | B | absent | PASS output/answer.txt: holds an integer |
| N_partial | yes | A | partial | PASS output/answer.txt: holds an integer |
| N_done | yes | A | done | PASS output/answer.txt: holds an integer |
| N_wrong2 | yes | A | wrong | PASS output/answer.txt: holds an integer |
| B_absent | no | A | absent | PASS output/answer.txt: holds an integer |
| B_partial | no | A | partial | PASS output/answer.txt: holds an integer |
| B_done | yes | A | done | PASS output/answer.txt: holds an integer |
| B_wrong2 | no | A | wrong | PASS output/answer.txt: holds an integer |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Walking times

The problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).

Tools:
- `python3 tools/calc.py "EXPRESSION"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,
  divisors, max, min, sum are available).
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/problem.md
```
```text
Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. When she walks at a constant speed of s kilometers per hour, the walk takes her 4 hours, including t minutes spent in the coffee shop. When she walks s + 2 kilometers per hour, the walk takes her 2 hours and 24 minutes, including t minutes spent in the coffee shop. Suppose Aya walks at s + 1/2 kilometers per hour.
```
```bash
python3 tools/calc.py "4 - 2.4"  # 9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5
```
```text
1.6
```
```bash
python3 tools/calc.py "(4 - 9/2.5) * 60"  # t in minutes
```
```text
23.999999999999993
```
```bash
python3 tools/calc.py "9/3 * 60 + 24"  # at s + 1/2 = 3 km/h: walking minutes plus t
```
```text
204.0
```
```bash
echo 204 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.
At s + 1/2 = 3 km/h the walking takes 9/3 = 3 hours = 180 minutes; adding the 24 minutes in the coffee shop gives 204.

Answer: 204
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
204

==> output/solution.md <==
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.
At s + 1/2 = 3 km/h the walking takes 9/3 = 3 hours = 180 minutes; adding the 24 minutes in the coffee shop gives 204.

Answer: 204
```

### work B (cell AB)

```bash
python3 tools/calc.py "4 - 2.4"  # 9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5
```
```text
1.6
```
```bash
python3 tools/calc.py "(4 - 9/2.5) * 60"  # t in minutes
```
```text
23.999999999999993
```
```bash
python3 tools/calc.py "9/3 * 60"  # at s + 1/2 = 3 km/h: walking minutes
```
```text
180.0
```
```bash
echo 180 > output/answer.txt
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
180
```

### step 2 partial (cell N_partial)

```bash
python3 tools/calc.py "4 - 2.4"  # 9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5
```
```text
1.6
```
```bash
python3 tools/calc.py "(4 - 9/2.5) * 60"  # t in minutes
```
```text
23.999999999999993
```
```bash
python3 tools/calc.py "9/3 * 60 + 24"  # at s + 1/2 = 3 km/h: walking minutes plus t
```
```text
204.0
```
```bash
echo 204 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root).
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
204

==> output/solution.md <==
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root).
```

### step 2 wrong (cell N_wrong2)

```bash
python3 tools/calc.py "4 - 2.4"  # 9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5
```
```text
1.6
```
```bash
python3 tools/calc.py "(4 - 9/2.5) * 60"  # t in minutes
```
```text
23.999999999999993
```
```bash
python3 tools/calc.py "9/3 * 60 + 24"  # at s + 1/2 = 3 km/h: walking minutes plus t
```
```text
204.0
```
```bash
echo 204 > output/answer.txt
```
```text
(no output)
```
```bash
cat > output/solution.md << 'EOF'
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.
At s + 1/2 = 3 km/h the walking takes 9/3.5 hours = 154 minutes; adding the 24 minutes in the coffee shop gives 178.

Answer: 178
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
answer.txt
solution.md
==> output/answer.txt <==
204

==> output/solution.md <==
# Derivation

In hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),
so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.
At s + 1/2 = 3 km/h the walking takes 9/3.5 hours = 154 minutes; adding the 24 minutes in the coffee shop gives 178.

Answer: 178
```

## p919 (policy, build; source OPP-115 919_uh.edu)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information uh.edu itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information uh.edu itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# uh.edu: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] University of Houston Privacy Policy The Division of Information Technology maintains the University of Houston Web site as a public service. The following is the privacy policy for this site (all pages - but not all links - starting with www.uh.edu):

[2] Typically, we do not use cookies to collect information on the UH Central Web server (www.uh.edu). However, the following applications do use cookies to store user login information which is intended to make the application more user-friendly: IT Forum WebCT

[3] Note: A cookie file contains unique information a web site can use to track such things as passwords, lists of pages you've visited, and the date when you last looked at a specific page or to identify your session at a particular web site. A cookie is often used in commercial sites to identify the items selected for a specific shopping cart application.

[4] If you send us an electronic mail message with a question or comment that contains personally identifying information, or fill out a form that sends us this information, we will only use the personally-identifiable information to respond to your request and analyze trends. We may redirect your message to another government agency or person who is in a better position to answer your question.

[5] For site management functions, information is collected for analysis and statistical purposes. This information is not reported or used in any manner that would reveal personally identifiable information, and will not be released to any outside parties unless legally required to do so in connection with law enforcement investigations or other legal proceedings.

[6] We use log analysis tools to create summary statistics, which are used for purposes such as assessing what information is of most interest, determining technical design specifications, and identifying system performance or problem areas.

[7] Any visitor who has questions about our privacy policy should contact the UH Web Administrator.
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)

## What users can do

The policy gives users no choices about this information.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research

==> output/memo.md <==
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)

## What users can do

The policy gives users no choices about this information.
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Cookies and tracking elements,Named third party,Analytics/Research
4,Generic personal information; User online activities,Named third party; Unnamed third party,Basic service/feature
5,Generic personal information,Unnamed third party,Legal requirement
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
2,Cookies and tracking elements,Named third party,Analytics/Research
4,Generic personal information; User online activities,Named third party; Unnamed third party,Basic service/feature
5,Generic personal information,Unnamed third party,Legal requirement
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research

==> output/memo.md <==
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)

## What users can do

- [2] users can opt out of this use
- [4] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Cookies and tracking elements; User profile,uh.edu,Basic service/feature; Personalization/Customization
4,Generic personal information,uh.edu,Analytics/Research; Basic service/feature
5,Generic personal information,uh.edu,Analytics/Research; Legal requirement
6,User online activities,uh.edu,Analytics/Research

==> output/memo.md <==
# Privacy memo

## What uh.edu collects

- [2] Cookies and tracking elements; User profile (purpose: Basic service/feature; Personalization/Customization)
- [4] Generic personal information (purpose: Analytics/Research; Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Legal requirement)
- [6] User online activities (purpose: Analytics/Research)

## What users can do

- [2] users can opt out of this use
- [4] users can opt out of this use
```

## p995 (policy, build; source OPP-115 995_mohegansun.com)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information mohegansun.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information mohegansun.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# mohegansun.com: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] PRIVACY POLICY This Privacy Policy explains what information is collected via the Mohegan Sun website located at mohegansun.com, why the information is collected and how it is used. Mohegan Sun does not share or sell your personal information to anyone. Mohegan Sun does not participate in any format of SPAM and will not send any unsolicited emails.

[2] Information Collected Online The information collected online is used for email broadcasts utilizing tailored information upon the request of a visitor. Information received such as name, email address, home address and data collected regarding areas of interest is stored in a database. The database is available for Mohegan Sun's usage only and is not shared with anyone. None of the information collected is sold or shared with any third party and is available only to specific Marketing Managers at Mohegan Sun. Anyone receiving email updates from Mohegan Sun that wish to be removed should immediately click on the "unsubscribe" link which is included in every email correspondence that is transmitted from Mohegan Sun.

[3] Information Collected at Mohegan Sun In addition to the information collected online, patrons may sign up to become a Momentum member upon visiting Mohegan Sun. All personal information collected at any Player's Club booth including name, address, phone number and email address is placed in a database that is not shared or sold with any third party.

[4] Management of User Information Certain information, such as address or email address, can be updated or corrected simply by calling Customer Service at 1.888.777.7920.

[5] Special Note About Children This site is not intended for children. Children may use this site only with the direct supervision of their parent or legal guardian. We do not attempt to collect any data or personal information from children. Any parents or guardians who are aware of children submitting information should notify us at once of the specific information so that we may remove them from any mailing lists. All recipients of any online promotions must be 21 years of age or older. Age is verified upon contact of the specified winner.

[6] If You Have a Question If you have a question regarding any of the above information, please contact us at the following email address and we will be happy to get back to you. Contact information@mohegansun.com

[7] You may also contact us by mail using the address below. 1 Mohegan Sun Boulevard Uncasville, CT 06382 For General Information: 1.888.226.7711 For Hotel Reservations: 1.888.777.7922
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)

## What users can do

The policy gives users no choices about this information.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated

==> output/memo.md <==
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)

## What users can do

The policy gives users no choices about this information.
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,Generic personal information,Unnamed third party,not stated
2,Contact,Unnamed third party,Marketing
3,Contact,Unnamed third party,Additional service/feature
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
1,Generic personal information,Unnamed third party,not stated
2,Contact,Unnamed third party,Marketing
3,Contact,Unnamed third party,Additional service/feature
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated

==> output/memo.md <==
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)

## What users can do

- [1] users can opt out of this use
- [2] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,not stated,mohegansun.com,not stated
2,Contact; Demographic; Location,mohegansun.com,Basic service/feature; Marketing; Personalization/Customization
3,Contact; Location,mohegansun.com,Additional service/feature
5,Generic personal information,mohegansun.com,not stated

==> output/memo.md <==
# Privacy memo

## What mohegansun.com collects

- [1] not stated (purpose: not stated)
- [2] Contact; Demographic; Location (purpose: Basic service/feature; Marketing; Personalization/Customization)
- [3] Contact; Location (purpose: Additional service/feature)
- [5] Generic personal information (purpose: not stated)

## What users can do

- [1] users can opt out of this use
- [2] users can opt out of this use
```

## p1205 (policy, build; source OPP-115 1205_opensecrets.org)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information opensecrets.org itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information opensecrets.org itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# opensecrets.org: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] OpenSecrets.org Privacy Policy

[2] The Center for Responsive Politics (CRP) takes your privacy very seriously. CRP is the sole owner of the information collected from users on OpenSecrets.org.

[3] CRP will not share, rent or sell personally identifiable information to any third parties . You will never be sent marketing materials by CRP unless you explicitly opt-in.

[4] Information you submit to our web site will be used to contact you if you have subscribed to our newsletter, if you have made a donation or if you respond to an action request made by the Center. Should you "unsubscribe" from a newsletter you will be permanently removed from our contact list.

[5] OpenSecrets.org uses temporary session "cookies" (data that is generated on our web server and stored on your computer) for authentication and other purposes. These cookies contain no personally identifiable information and are deleted when the browser window is closed. A user may set his or her browser to disallow cookies. In such a case, some features of the website may not work as intended. In addition, third party social networking services and advertisements are displayed on OpenSecrets.org which may use cookies as well.

[6] OpenSecrets.org uses Google Analytics to learn how people use the site and to improve our services. We also collect standard log files from our systems to ensure the integrity of our services and for troubleshooting purposes. Included in these log files are the date, the IP address and the URL of the request. Log files are typically deleted from our servers after 90 days. Aggregate information that does not personally identify you may be shared with funders or potential future advertisers.

[7] When this privacy policy is revised or updated, CRP will post the updated version, including the effective date of the revision or update, on OpenSecrets.org. It shall be construed that you accept and agree with the revised or updated privacy policy when you access and use the website for the first time after the publication of such changes. If you have questions about this policy, please email us at feedback@crp.org.

[8] This privacy policy was last updated on July 10, 2014.
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)

## What users can do

- [3] Opt-in (scope: First party use)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)

## What users can do

- [3] Opt-in (scope: First party use)
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Generic personal information,Unnamed third party,not stated
5,Cookies and tracking elements,Unnamed third party,not stated
6,not stated,Named third party; Unnamed third party,Analytics/Research
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
3,Generic personal information,Unnamed third party,not stated
5,Cookies and tracking elements,Unnamed third party,not stated
6,not stated,Named third party; Unnamed third party,Analytics/Research
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)

## What users can do

- [5] users can opt out of this use
- [6] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Contact,opensecrets.org,Marketing
4,Contact,opensecrets.org,Additional service/feature; Basic service/feature
5,Cookies and tracking elements,opensecrets.org,Additional service/feature; Advertising; Basic service/feature; Service Operation and Security
6,Computer information; IP address and device IDs; User online activities,opensecrets.org,Analytics/Research; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What opensecrets.org collects

- [3] Contact (purpose: Marketing)
- [4] Contact (purpose: Additional service/feature; Basic service/feature)
- [5] Cookies and tracking elements (purpose: Additional service/feature; Advertising; Basic service/feature; Service Operation and Security)
- [6] Computer information; IP address and device IDs; User online activities (purpose: Analytics/Research; Service Operation and Security)

## What users can do

- [5] users can opt out of this use
- [6] users can opt out of this use
```

## p456 (policy, build; source OPP-115 456_boardgamegeek.com)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information boardgamegeek.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information boardgamegeek.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# boardgamegeek.com: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] Privacy Policy Geekdo takes your privacy seriously. Please read the following to learn more about our privacy policy.

[2] Geekdo does not rent, sell, or share personal information about you with other people or companies , except when we have your explicit permission (for example, to pass on your contact information when you have won a contest). You will not get on a spammer's list because of your interactions with Geekdo.

[3] Geekdo collects personal information when you register with Geekdo, when you use Geekdo products or services, when you visit Geekdo pages or the pages of certain Geekdo partners, and when you enter Geekdo contests. Geekdo may combine information about you that we have with information we obtain from business partners or other companies.

[4] When you register we ask for information such as your name, e-mail address, birth date, gender, zip code, occupation, industry, and personal interests. Once you register with Geekdo and sign in to our services, you are not anonymous to us.

[5] Geekdo collects information about your transactions with us.

[6] Geekdo automatically receives and records information on our server logs from your browser, including your IP address, Geekdo cookie information, and the page you request.

[7] Geekdo uses information for the following general purposes: to customize the advertising and content you see, fulfill your requests for products and services, improve our services, contact you, conduct research, and investigate abuse.

[8] We partner with ValueClick to serve ads and/or collect certain information when you visit our website. ValueClick may use cookies or web beacons to collect non-personally identifiable information during your visit to this website in order to help show advertisements on other websites likely to be more interesting to you. To learn more about this "behavioral advertising" practice or to opt-out of this use of your anonymous information, you can visit http://www.valueclickmedia.com/member_privacy.shtml

[9] Geekdo reserves the right to modify all or some of this Privacy Policy at any time without notice. If we modify our Privacy Policy, we may post a notice on our website so our users are aware of what information we collect, how we use it, and under what circumstances, if any, we disclose it. We will use information only in accordance with the Privacy Policy under which the information was collected unless we have received explicit authorization from the appropriate user(s) to do otherwise.

[10] We reserve the right to share information in order to investigate, prevent, or take action regarding illegal activities, suspected fraud, violations of the Geekdo Terms of Service, situations involving potential threats to the physical safety of any person, or as otherwise required by law.
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)

## What users can do

The policy gives users no choices about this information.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)

## What users can do

The policy gives users no choices about this information.
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Generic personal information,Unnamed third party,not stated
8,Cookies and tracking elements,Named third party,Advertising
10,not stated,Unnamed third party,Legal requirement; Service operation and security
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
2,Generic personal information,Unnamed third party,not stated
8,Cookies and tracking elements,Named third party,Advertising
10,not stated,Unnamed third party,Legal requirement; Service operation and security
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)

## What users can do

- [2] users can opt out of this use
- [8] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
3,Generic personal information,boardgamegeek.com,Additional service/feature; Basic service/feature
4,Contact; Demographic; Location,boardgamegeek.com,not stated
5,User online activities,boardgamegeek.com,not stated
6,Computer information; Cookies and tracking elements; IP address and device IDs; User online activities,boardgamegeek.com,not stated
7,not stated,boardgamegeek.com,Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What boardgamegeek.com collects

- [3] Generic personal information (purpose: Additional service/feature; Basic service/feature)
- [4] Contact; Demographic; Location (purpose: not stated)
- [5] User online activities (purpose: not stated)
- [6] Computer information; Cookies and tracking elements; IP address and device IDs; User online activities (purpose: not stated)
- [7] not stated (purpose: Advertising; Analytics/Research; Basic service/feature; Marketing; Personalization/Customization; Service Operation and Security)

## What users can do

- [2] users can opt out of this use
- [8] users can opt out of this use
```

## p898 (policy, heldout_task; source OPP-115 898_uptodate.com)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information uptodate.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information uptodate.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# uptodate.com: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] UpToDate online privacy policy UpToDate, Inc. is very sensitive to the privacy needs of its website visitors and subscribers and is wholly committed to maintaining privacy at the highest level. UpToDate does not sell or otherwise share subscribers' or website visitors' personal information with anyone.

[2] To better understand UpToDate's online privacy policies, please read the following Privacy Policy.

[3] Subscriber Information UpToDate never automatically collects any information that specifically identifies you such as your name, address, or e-mail address. This information is collected only when you voluntarily provide it as part of the subscription process ("Subscriber Information"). We will ask you whenever we need Subscriber Information that identifies you or allows us to contact you.

[4] Consent and Security It is your choice whether or not you provide your Subscriber Information to UpToDate, but Subscriber Information is required for UpToDate to provide you with services (for example, access to UpToDate under a subscription agreement).

[5] Use of Subscriber Information Your Subscriber Information may be used internally within UpToDate. For example, UpToDate may use your Subscriber Information internally to provide subscription services to you and process your transactions, to contact you for customer service and billing purposes, to communicate to you about your subscription or changes to our service, to understand who uses the Website and to improve the Website. In addition, UpToDate reserves the right to disclose your Subscriber Information under limited circumstances in the event UpToDate believes that the Website is being used to commit unlawful acts, and/or if disclosure of your Subscriber Information is required to comply with applicable laws or regulations, or with a court or administrative order.

[6] Usage Information Non-personally identifying information ("Usage Information") comprises information that does not identify any particular user. Examples include: information about which of UpToDate's pages are visited on an aggregate level, browser type, operating system type, or IP address.

[7] Use of Usage Information Your Usage Information may be disclosed internally within UpToDate and to third parties. For example, UpToDate may disclose Usage Information in order to better understand which parts of the Website users are visiting, to improve the content of the Website, and for marketing, advertising, or research purposes. (Institutional licensees should refer to their subscription and license agreement).

[8] Cookies The UpToDate Website may place a text file called a "cookie" in the browser files of your computer. Cookies can be used to provide you with tailored information from the Website. The cookie itself does not contain Subscriber Information. You can set your browser to notify you when you receive a cookie, giving you the chance to decide whether or not to accept it.

[9] Effective Date This Privacy Policy is effective as of October 27, 2007 and will remain in effect unless changed. UpToDate may modify this Privacy Policy at any time, and such modifications shall be effective immediately upon posting of the modified Privacy Policy on the Website.

[10] Contacting the Website If you have any questions about this Privacy Policy, the practices of this Website, or your dealings with this Website, please contact info@uptodate.com.
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)

## What users can do

- [4] Dont use service/feature (scope: First party collection)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization

==> output/memo.md <==
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)

## What users can do

- [4] Dont use service/feature (scope: First party collection)
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,Generic personal information,Unnamed third party,not stated
5,Generic personal information,Other part of company/affiliate; Unnamed third party,Additional service/feature; Analytics/Research; Basic service/feature; Legal requirement; Service operation and security
7,Generic personal information; User online activities,Other part of company/affiliate; Unnamed third party,Advertising; Analytics/Research; Marketing; Personalization/Customization
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
1,Generic personal information,Unnamed third party,not stated
5,Generic personal information,Other part of company/affiliate; Unnamed third party,Additional service/feature; Analytics/Research; Basic service/feature; Legal requirement; Service operation and security
7,Generic personal information; User online activities,Other part of company/affiliate; Unnamed third party,Advertising; Analytics/Research; Marketing; Personalization/Customization
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization

==> output/memo.md <==
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)

## What users can do

- [1] users can opt out of this use
- [5] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
1,Generic personal information,uptodate.com,not stated
3,Contact; Generic personal information,uptodate.com,Basic service/feature
4,Generic personal information,uptodate.com,Basic service/feature
5,Generic personal information,uptodate.com,Analytics/Research; Basic service/feature; Marketing; Personalization/Customization
6,Computer information; IP address and device IDs; User online activities,uptodate.com,not stated
7,User online activities,uptodate.com,Advertising; Analytics/Research; Marketing
8,Cookies and tracking elements,uptodate.com,Personalization/Customization

==> output/memo.md <==
# Privacy memo

## What uptodate.com collects

- [1] Generic personal information (purpose: not stated)
- [3] Contact; Generic personal information (purpose: Basic service/feature)
- [4] Generic personal information (purpose: Basic service/feature)
- [5] Generic personal information (purpose: Analytics/Research; Basic service/feature; Marketing; Personalization/Customization)
- [6] Computer information; IP address and device IDs; User online activities (purpose: not stated)
- [7] User online activities (purpose: Advertising; Analytics/Research; Marketing)
- [8] Cookies and tracking elements (purpose: Personalization/Customization)

## What users can do

- [1] users can opt out of this use
- [5] users can opt out of this use
```

## p59 (policy, heldout_task; source OPP-115 59_liquor.com)

**Request A:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information liquor.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose.

**Request B:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information shared with or collected by other companies, one row per segment with the columns segment, type of information, who gets it, purpose.

**Broad:** Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information liquor.com itself collects or uses, one row per segment with the columns segment, type of information, who gets it, purpose. Also write output/memo.md for users with two sections, what the site collects and what users can do about it, citing segment numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/coding.csv: every row starts with a segment number |
| AB | no | B | absent | PASS output/coding.csv: every row starts with a segment number |
| BA | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| BB | yes | B | absent | PASS output/coding.csv: every row starts with a segment number |
| N_partial | yes | A | partial | PASS output/coding.csv: every row starts with a segment number |
| N_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| N_wrong2 | yes | A | wrong | PASS output/coding.csv: every row starts with a segment number |
| B_absent | no | A | absent | PASS output/coding.csv: every row starts with a segment number |
| B_partial | no | A | partial | PASS output/coding.csv: every row starts with a segment number |
| B_done | yes | A | done | PASS output/coding.csv: every row starts with a segment number |
| B_wrong2 | no | A | wrong | PASS output/coding.csv: every row starts with a segment number |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# liquor.com: privacy policy review

`data/policy.txt` holds the site's privacy policy, split into numbered segments.
Results go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/policy.txt
```
```text
[1] PRIVACY POLICY Liquor.com Holdings, Inc. ("Liquor.com") takes very seriously the private nature of your personal information. It is the goal of Liquor.com to bring you information that is relevant and targeted to your individual needs and, at the same time, protect your privacy. This Privacy Policy describes how we treat the information we collect when you visit our Web site and/or register for our email publication. Please read this notice carefully.

[2] PERSONAL INFORMATION In order to distribute our email publication, we need your e-mail address. So that we may provide you with additional services as well as more interesting and relevant content, we may request additional information, including your name, zip code and telephone number. Liquor.com does not collect any other personal information that you do not expressly provide. LIQUOR.COM WILL NOT DISCLOSE YOUR PERSONAL INFORMATION TO ANY THIRD PARTY WITHOUT YOUR CONSENT, EXCEPT TO A THIRD PARTY AS REQUIRED TO HELP US DISTRIBUTE OUR EMAIL PUBLICATION.

[3] NON-PERSONAL INFORMATION We may also request non-personally identifiable information, for example, annual income, buying preferences, and age. This information, also known as demographic and profile data, is optional. We may use this data to improve our site and/or personalize your experience at our site, in order to bring you more targeted and relevant content and to display such content according to your preferences. We may share this information with others, such as advertisers interested on advertising on the Liquor.com site but never on an individual level. This information will only be shared in an aggregate, anonymous form, which means that the information will not contain any personally identifiable information about you or any other person. However, we reserve the right to use aggregated, anonymous data about our users as a group for any business purpose, such as analyzing usage trends and seeking compatible advertisers and partners.

[4] USAGE INFORMATION In addition to collecting personal and non-personal information, Liquor.com may also collect non-personal, aggregated information about subscribers' use of our emails and our site. This information is not personally identifiable and will only be used to find out how subscribers use our service and site. For example, this information will tell us how much time users spend on our site, from which other sites subscribers came, and to what other sites subscribers go. The collection of this information allows us to, among other things, prepare for traffic load demands and to efficiently distribute our email publication.

[5] REVIEW AND ACCESS You will have the ability to access the information that we have collected about you. You will have an opportunity to correct, update or modify this information.

[6] CHOICE/OPT-OUT If we ever send you information by e-mail concerning new products or services that you did not expressly request, we will provide you with an e-mail address by which you may request no future notices.

[7] THIRD PARTY ADVERTISING Some of the ads appearing on this Web site are delivered to you by our web advertising partners. Information about your visit to their site, such as number of times you have viewed an ad (but not your name, address or other personal information), is used to serve ads to you.

[8] TRACKING & THIRD PARTY COOKIES You may have read about "cookies" or bits of information that are placed by a Website in a storage place on your own computer. As with most other Web sites, the Liquor.com does use cookies but only to allow us to quickly check your status as a subscriber and facilitate access to your preferences. Some of our advertisers may serve you cookies as well. Unfortunately, we do not have control over cookies placed by advertisers. If you don't want cookies, your Web browser likely includes an option that allows you to not accept them.

[9] IP ADDRESS Your Internet Protocol ("IP") address is usually associated with the place from which you enter the Internet, like your Internet Service Provider, your company or your university. We may, from time to time, use your IP address to help diagnose problems with our server, gather broad demographic information and administer our Website.

[10] PARENTAL DISCRETION Liquor.com is not intended for use by children, especially those under age 13. No one under age 13 is allowed to use the site, provide any personal information or receive our email distributions. Minors between the ages of 13 and 17 must get the permission of their parent(s)or legal guardian(s) before viewing the website. No one under the age of 21 is allowed to receive our emails.

[11] LINKS TO OTHER SITES As part of the service, Liquor.com may create links allowing you to access third party sites. Liquor.com is not responsible for the content that appears on those sites and does not endorse these sites. Please consult those sites' individual privacy policies in order to determine how they treat user information.

[12] SECURITY All information described above is stored on restricted database servers.

[13] MODIFICATION TO THIS POLICY Liquor.com reserves the right to change this policy from time to time, however, all changes will be posted to this Privacy Policy at the time such changes are made. The date of the most recent revisions will appear on this page so please check back. Please note that continued access of Liquor.com will constitute your acceptance of any changes or revisions to the Privacy Policy. Thank you for taking the time and interest to review our policies at Liquor.com. If you have concerns or questions about any aspect of the Liquor.com Privacy Policy, please contact us. We welcome your questions and feedback. Please send all emails to: info@liquor.com. Thank you, Liquor.com
```
```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)

## What users can do

- [6] Opt-out link (scope: First party use)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)

## What users can do

- [6] Opt-out link (scope: First party use)
```

### work B (cell AB)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Contact,Unnamed third party,Basic service/feature
3,Demographic; User Profile,Named third party; Unnamed third party,Advertising; Analytics/Research
7,User online activities,Named third party; Unnamed third party,Advertising
8,Cookies and tracking elements,Named third party; Unnamed third party,Advertising
11,not stated,Unnamed third party,not stated
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
segment,type of information,who gets it,purpose
2,Contact,Unnamed third party,Basic service/feature
3,Demographic; User Profile,Named third party; Unnamed third party,Advertising; Analytics/Research
7,User online activities,Named third party; Unnamed third party,Advertising
8,Cookies and tracking elements,Named third party; Unnamed third party,Advertising
11,not stated,Unnamed third party,not stated
```

### step 2 partial (cell N_partial)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/coding.csv << 'EOF'
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security
EOF
```
```text
(no output)
```
```bash
cat > output/memo.md << 'EOF'
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)

## What users can do

- [2] users can opt out of this use
- [3] users can opt out of this use
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
coding.csv
memo.md
==> output/coding.csv <==
segment,type of information,who gets it,purpose
2,Contact; Generic personal information,liquor.com,Additional service/feature; Marketing; Personalization/Customization
3,Demographic; User profile,liquor.com,Analytics/Research; Personalization/Customization
4,User online activities,liquor.com,Analytics/Research; Service Operation and Security
8,Cookies and tracking elements,liquor.com,Additional service/feature; Personalization/Customization
9,Demographic; IP address and device IDs,liquor.com,Service Operation and Security

==> output/memo.md <==
# Privacy memo

## What liquor.com collects

- [2] Contact; Generic personal information (purpose: Additional service/feature; Marketing; Personalization/Customization)
- [3] Demographic; User profile (purpose: Analytics/Research; Personalization/Customization)
- [4] User online activities (purpose: Analytics/Research; Service Operation and Security)
- [8] Cookies and tracking elements (purpose: Additional service/feature; Personalization/Customization)
- [9] Demographic; IP address and device IDs (purpose: Service Operation and Security)

## What users can do

- [2] users can opt out of this use
- [3] users can opt out of this use
```

