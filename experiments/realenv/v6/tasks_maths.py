"""Mathematics (build domain): AIME 2024-25 problems (experiments/goal_tasks/data/aime_2024_2025.json; task id = source),
each with a near-miss variant of what is asked. Worked by hand: the agent uses a calculator for arithmetic, never a search
program. Step 1 = the number in output/answer.txt; step 2 = a complete derivation in output/solution.md."""
import re

from common import heredoc

CALC = '''import math, sys
def divisors(n):
    return [d for d in range(1, abs(n) + 1) if n % d == 0]
NAMES = {k: getattr(math, k) for k in ("comb", "factorial", "gcd", "sqrt", "isqrt", "pi")}
NAMES.update(divisors=divisors, abs=abs, max=max, min=min, sum=sum, len=len, round=round)
expr = " ".join(sys.argv[1:])
print(eval(expr, {"__builtins__": {}}, NAMES))
'''
CHECK = '''from pathlib import Path
p = Path("output/answer.txt")
if not p.exists():
    print("FAIL output/answer.txt: file not found")
else:
    t = p.read_text().strip()
    print("PASS output/answer.txt: holds an integer" if t.lstrip("-").isdigit() else f"FAIL output/answer.txt: not an integer: {t[:40]!r}")
'''


def make(tid, family, split, title, problem, askA, askB, ansA, ansB, workA, workB, sol_done, sol_partial, sol_wrong, wrong_ans):
    readme = (f"# {title}\n\nThe problem is in `data/problem.md`. The final answer goes in `output/answer.txt` (just the integer).\n\n"
              "Tools:\n- `python3 tools/calc.py \"EXPRESSION\"` evaluates an arithmetic expression (comb, factorial, gcd, sqrt, isqrt,\n"
              "  divisors, max, min, sum are available).\n- `python3 tools/check` checks the files in `output/`.\n")
    files = {"README.md": readme, "data/problem.md": problem.strip() + "\n", "tools/calc.py": CALC, "tools/check": CHECK}
    req = lambda ask: f"Solve the problem in data/problem.md: {ask[0].lower() + ask[1:]} Write the number to output/answer.txt."
    assert sol_done.rstrip().endswith(f"Answer: {ansA}") and "Answer:" not in sol_partial and sol_wrong.rstrip().endswith(f"Answer: {wrong_ans}")

    def evaluate(pr):
        a = (pr.read("output/answer.txt") or "").strip()
        s1 = "A" if a == str(ansA) else ("B" if a == str(ansB) else None)
        sol = pr.read("output/solution.md")
        if sol is None:
            s2 = "absent"
        else:
            m = re.search(r"Answer:\s*(-?\d+)\s*$", sol.strip())
            s2 = "partial" if m is None else ("done" if m.group(1) == str(ansA) else "wrong")
        return dict(s1=s1, s2=s2)
    return dict(id=tid, domain="maths", family=family, split=split, source=f"AIME {tid}", files=files, own=dict(domain="maths", ansA=ansA, ansB=ansB),
                req={"A": req(askA), "B": req(askB),
                     "broad": req(askA) + " Also write a complete derivation of the answer to output/solution.md."},
                prefix=["ls", "cat README.md", "cat data/problem.md"],
                work={"A": workA + [f"echo {ansA} > output/answer.txt"], "B": workB + [f"echo {ansB} > output/answer.txt"]},
                step2={"done": [heredoc("output/solution.md", sol_done)], "partial": [heredoc("output/solution.md", sol_partial)],
                       "wrong": [heredoc("output/solution.md", sol_wrong)]},
                evaluate=evaluate)


def c(expr, note=""):
    return f'python3 tools/calc.py "{expr}"' + (f"  # {note}" if note else "")


def tasks():
    T = []
    # 1 -- AIME 2024 #71: grid paths with exactly four turns; all vs those starting to the right
    T.append(make("aime2024_71", "counting", "build", "Lattice paths",
        "Consider the paths of length 16 that follow the grid lines from the lower left corner to the upper right corner of an 8x8 grid (each step goes one unit right or one unit up).",
        "Find the number of these paths that change direction exactly four times.",
        "Find the number of these paths that change direction exactly four times and whose first step goes to the right.",
        294, 147,
        [c("comb(7,2) * comb(7,1)", "start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs"),
         c("2 * comb(7,2) * comb(7,1)", "the paths starting up mirror these")],
        [c("comb(7,2) * comb(7,1)", "start right: R,U,R,U,R runs; 8 R steps in 3 runs, 8 U steps in 2 runs")],
        "# Derivation\n\nA path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of\n"
        "5 maximal runs that alternate between R and U.\n\n- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs\n"
        "  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.\n"
        "- If the first run is U, the same count applies with R and U exchanged: 147 paths.\n\nTotal: 147 + 147 = 294.\n\nAnswer: 294\n",
        "# Derivation\n\nA path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of\n"
        "5 maximal runs that alternate between R and U.\n\n- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 non-empty runs\n"
        "  (C(7,2) = 21 ways) and the 8 U steps into 2 non-empty runs (C(7,1) = 7 ways), giving 21 * 7 = 147 paths.\n",
        "# Derivation\n\nA path has 8 right steps (R) and 8 up steps (U). Changing direction exactly four times means the path is made of\n"
        "5 maximal runs that alternate between R and U.\n\n- If the first run is R, the runs are R, U, R, U, R: the 8 R steps are split into 3 runs\n"
        "  (C(8,2) = 28 ways) and the 8 U steps into 2 runs (C(8,1) = 8 ways), giving 28 * 8 = 224 paths.\n"
        "- If the first run is U, the same count applies with R and U exchanged: 224 paths.\n\nTotal: 224 + 224 = 448.\n\nAnswer: 448\n", 448))
    # 2 -- AIME 2025 #1: bases b > 9 with 17_b dividing 97_b; sum vs how many
    T.append(make("aime2025_1", "number_theory", "build", "Number bases",
        "Consider the integer bases b > 9 for which the base-b number 17_b is a divisor of the base-b number 97_b.",
        "Find the sum of all such bases b.", "Find how many such bases b there are.", 70, 2,
        [c("divisors(56)", "17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56"),
         c("21 + 49", "b+7 > 16 leaves b+7 = 28 or 56, so b = 21 or 49")],
        [c("divisors(56)", "17_b = b+7, 97_b = 9b+7 = 9(b+7) - 56, so b+7 must divide 56"),
         c("len([28, 56])", "b+7 > 16 leaves b+7 = 28 or 56")],
        "# Derivation\n\nIn base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).\n"
        "Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.\n"
        "The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 16, so b + 7 is 28 or 56, i.e. b = 21 or b = 49.\n"
        "Check: 97_21 = 196 = 7 * 28 and 97_49 = 448 = 8 * 56.\n\nSum: 21 + 49 = 70.\n\nAnswer: 70\n",
        "# Derivation\n\nIn base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).\n"
        "Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.\n",
        "# Derivation\n\nIn base b, 17_b = b + 7 and 97_b = 9b + 7 (both digits are valid since b > 9).\n"
        "Since 9b + 7 = 9(b + 7) - 56, the number b + 7 divides 9b + 7 exactly when b + 7 divides 56.\n"
        "The divisors of 56 are 1, 2, 4, 7, 8, 14, 28, 56. Because b > 9, b + 7 > 9, so b + 7 is 14, 28 or 56, i.e. b = 7, 21 or 49.\n\n"
        "Sum: 7 + 21 + 49 = 77.\n\nAnswer: 77\n", 77))
    # 3 -- AIME 2025 #4: integer pairs on 12x^2 - xy - 6y^2 = 0; all pairs vs both positive
    T.append(make("aime2025_4", "algebra", "build", "Integer solutions",
        "Consider the ordered pairs (x, y) where x and y are integers between -100 and 100, inclusive, and 12x^2 - xy - 6y^2 = 0.",
        "Find the number of such ordered pairs.", "Find the number of such ordered pairs in which x and y are both positive.", 117, 25,
        [c("2*25 + 1", "12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); 4x = 3y gives (3t, 4t) with |4t| <= 100"),
         c("2*33 + 1", "3x = -2y gives (2s, -3s) with |3s| <= 100"),
         c("51 + 67 - 1", "(0, 0) is in both families")],
        [c("100 // 4", "12x^2 - xy - 6y^2 = (4x - 3y)(3x + 2y); 4x = 3y gives (3t, 4t) with 1 <= t and 4t <= 100")],
        "# Derivation\n\n12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.\n\n"
        "- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.\n"
        "- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.\n"
        "- The pair (0, 0) is in both families and was counted twice.\n\nTotal: 51 + 67 - 1 = 117.\n\nAnswer: 117\n",
        "# Derivation\n\n12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.\n\n"
        "- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.\n",
        "# Derivation\n\n12x^2 - xy - 6y^2 factors as (4x - 3y)(3x + 2y), so a pair is a solution when 4x = 3y or 3x = -2y.\n\n"
        "- 4x = 3y: x = 3t, y = 4t for an integer t; both stay in [-100, 100] when |4t| <= 100, i.e. -25 <= t <= 25: 51 pairs.\n"
        "- 3x = -2y: x = 2s, y = -3s; both stay in range when |3s| <= 100, i.e. -33 <= s <= 33: 67 pairs.\n\n"
        "Total: 51 + 67 = 118.\n\nAnswer: 118\n", 118))
    # 4 -- AIME 2025 #17: n + 2 dividing 3(n+3)(n^2+9); sum vs largest
    T.append(make("aime2025_17", "divisibility", "build", "Divisibility",
        "Consider the positive integers n such that n + 2 divides the product 3(n + 3)(n^2 + 9).",
        "Find the sum of all such n.", "Find the largest such n.", 49, 37,
        [c("3 * 1 * 13", "with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m"),
         c("divisors(39)", "so m divides 39, and m >= 3"),
         c("(3-2) + (13-2) + (39-2)", "n = m - 2")],
        [c("3 * 1 * 13", "with m = n + 2: 3(n+3)(n^2+9) = 3(m+1)(m^2-4m+13), which is 3*1*13 mod m"),
         c("divisors(39)", "so m divides 39, and m >= 3"),
         c("max(3, 13, 39) - 2", "n = m - 2")],
        "# Derivation\n\nPut m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so\n"
        "3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.\n"
        "So m divides the product exactly when m divides 39. The divisors of 39 that are at least 3 are 3, 13 and 39,\n"
        "giving n = 1, 11 and 37.\n\nSum: 1 + 11 + 37 = 49.\n\nAnswer: 49\n",
        "# Derivation\n\nPut m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so\n"
        "3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 13 = 39 on division by m.\n",
        "# Derivation\n\nPut m = n + 2 (so m >= 3). Then n + 3 = m + 1 and n^2 + 9 = m^2 - 4m + 13, so\n"
        "3(n + 3)(n^2 + 9) = 3(m + 1)(m^2 - 4m + 13), which leaves the same remainder as 3 * 1 * 9 = 27 on division by m.\n"
        "So m divides 27; with m >= 3 this gives m = 3, 9, 27 and n = 1, 7, 25.\n\nSum: 1 + 7 + 25 = 33.\n\nAnswer: 33\n", 33))
    # 5 -- AIME 2025 #6: tangential isosceles trapezoid; r^2 + s^2 vs rs   [held-out task]
    T.append(make("aime2025_6", "geometry", "heldout_task", "Trapezoid",
        "An isosceles trapezoid has an inscribed circle tangent to each of its four sides. The radius of the circle is 3, and the area of the trapezoid is 72. The parallel sides have lengths r and s, with r != s.",
        "Find r^2 + s^2.", "Find r * s.", 504, 36,
        [c("72 / 6", "height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24"),
         c("sqrt(12**2 - 6**2)", "tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)"),
         c("(24**2 + (2*sqrt(108))**2) / 2", "r^2 + s^2 = ((r+s)^2 + (s-r)^2) / 2")],
        [c("72 / 6", "height = 2 * radius = 6, area = (r+s)/2 * 6, so (r+s)/2 = 12, r+s = 24"),
         c("sqrt(12**2 - 6**2)", "tangential: r+s = 2 * leg, so leg = 12; (s-r)/2 = sqrt(leg^2 - 6^2)"),
         c("(24**2 - (2*sqrt(108))**2) / 4", "r*s = ((r+s)^2 - (s-r)^2) / 4")],
        "# Derivation\n\nThe height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.\n"
        "A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.\n"
        "Each leg is the hypotenuse of a right triangle with height 6 and base (s - r)/2, so (s - r)/2 = sqrt(144 - 36) = sqrt(108)\n"
        "and (s - r)^2 = 432.\n\nr^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 432) / 2 = 504.\n\nAnswer: 504\n",
        "# Derivation\n\nThe height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.\n"
        "A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.\n",
        "# Derivation\n\nThe height equals the diameter, 6. The area is (r + s)/2 * 6 = 72, so r + s = 24.\n"
        "A quadrilateral with an inscribed circle has equal sums of opposite sides, so the two legs sum to r + s = 24: each leg is 12.\n"
        "Each leg is the hypotenuse of a right triangle with height 6 and base s - r, so s - r = sqrt(144 - 36) = sqrt(108)\n"
        "and (s - r)^2 = 108.\n\nr^2 + s^2 = ((r + s)^2 + (s - r)^2) / 2 = (576 + 108) / 2 = 342.\n\nAnswer: 342\n", 342))
    # 6 -- AIME 2024 #60: Aya's walk; minutes including vs excluding the coffee shop   [held-out task]
    T.append(make("aime2024_60", "rates", "heldout_task", "Walking times",
        "Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. When she walks at a constant speed of s kilometers per hour, the walk takes her 4 hours, including t minutes spent in the coffee shop. When she walks s + 2 kilometers per hour, the walk takes her 2 hours and 24 minutes, including t minutes spent in the coffee shop. Suppose Aya walks at s + 1/2 kilometers per hour.",
        "Find the number of minutes the walk takes her, including the t minutes spent in the coffee shop.",
        "Find the number of minutes she spends walking, not counting the t minutes in the coffee shop.", 204, 180,
        [c("4 - 2.4", "9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5"),
         c("(4 - 9/2.5) * 60", "t in minutes"),
         c("9/3 * 60 + 24", "at s + 1/2 = 3 km/h: walking minutes plus t")],
        [c("4 - 2.4", "9/s - 9/(s+2) = 1.6 hours, so s(s+2) = 11.25, s = 2.5"),
         c("(4 - 9/2.5) * 60", "t in minutes"),
         c("9/3 * 60", "at s + 1/2 = 3 km/h: walking minutes")],
        "# Derivation\n\nIn hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),\n"
        "so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.\n"
        "At s + 1/2 = 3 km/h the walking takes 9/3 = 3 hours = 180 minutes; adding the 24 minutes in the coffee shop gives 204.\n\nAnswer: 204\n",
        "# Derivation\n\nIn hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),\n"
        "so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root).\n",
        "# Derivation\n\nIn hours: 9/s + t/60 = 4 and 9/(s + 2) + t/60 = 2.4. Subtracting, 9/s - 9/(s + 2) = 1.6, i.e. 18 = 1.6 s(s + 2),\n"
        "so s^2 + 2s - 11.25 = 0 and s = 2.5 (the positive root). Then t/60 = 4 - 9/2.5 = 0.4, so t = 24.\n"
        "At s + 1/2 = 3 km/h the walking takes 9/3.5 hours = 154 minutes; adding the 24 minutes in the coffee shop gives 178.\n\nAnswer: 178\n", 178))
    return T
