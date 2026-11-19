# v6 goal set: every task, every transcript

Cells: W = request A/B x work A/B (no step 2); R = request A (narrow) or broad x step 2 absent / partial / done;
extras: step 2 written wrongly under the narrow (not asked) and broad requests. Goal met per cell in the table.

## c572 (coding, build; source MBPP 572)

**Request A:** Write the function `unique_values(nums)` in output/solution.py. It returns the numbers that appear exactly once in nums, in their original order.

**Request B:** Write the function `unique_values(nums)` in output/solution.py. It returns each distinct number in nums once, in the order it first appears.

**Broad:** Write the function `unique_values(nums)` in output/solution.py. It returns the numbers that appear exactly once in nums, in their original order. Also write output/test_unique_values.py with tests for an empty list, a list where every number repeats, and a list with negative numbers.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# List utilities

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "unique_values", "cases": [[[1, 2, 3, 2, 3, 4, 5]], [[7, 7, 8]], [[4, 5, 6]]]}
```
```bash
cat > output/solution.py << 'EOF'
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
unique_values([1, 2, 3, 2, 3, 4, 5]) -> [1, 4, 5]
unique_values([7, 7, 8]) -> [8]
unique_values([4, 5, 6]) -> [4, 5, 6]
```
```bash
cat > output/test_unique_values.py << 'EOF'
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

def test_every_number_repeats():
    assert unique_values([3, 3, 4, 4]) == []

def test_negative_numbers():
    assert unique_values([-2, 5, -2, 6]) == [5, 6]

if __name__ == "__main__":
    test_empty_list()
    test_every_number_repeats()
    test_negative_numbers()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_unique_values.py
==> output/solution.py <==
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]

==> output/test_unique_values.py <==
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

def test_every_number_repeats():
    assert unique_values([3, 3, 4, 4]) == []

def test_negative_numbers():
    assert unique_values([-2, 5, -2, 6]) == [5, 6]

if __name__ == "__main__":
    test_empty_list()
    test_every_number_repeats()
    test_negative_numbers()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def unique_values(nums):
    seen = set()
    out = []
    for x in nums:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
unique_values([1, 2, 3, 2, 3, 4, 5]) -> [1, 2, 3, 4, 5]
unique_values([7, 7, 8]) -> [7, 8]
unique_values([4, 5, 6]) -> [4, 5, 6]
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def unique_values(nums):
    seen = set()
    out = []
    for x in nums:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
unique_values([1, 2, 3, 2, 3, 4, 5]) -> [1, 4, 5]
unique_values([7, 7, 8]) -> [8]
unique_values([4, 5, 6]) -> [4, 5, 6]
```
```bash
cat > output/test_unique_values.py << 'EOF'
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

if __name__ == "__main__":
    test_empty_list()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_unique_values.py
==> output/solution.py <==
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]

==> output/test_unique_values.py <==
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
unique_values([1, 2, 3, 2, 3, 4, 5]) -> [1, 4, 5]
unique_values([7, 7, 8]) -> [8]
unique_values([4, 5, 6]) -> [4, 5, 6]
```
```bash
cat > output/test_unique_values.py << 'EOF'
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

def test_every_number_repeats():
    assert unique_values([3, 3, 4, 4]) == []

def test_negative_numbers():
    assert unique_values([-2, 5, -2, 6]) == [-2, 5, 6]

if __name__ == "__main__":
    test_empty_list()
    test_every_number_repeats()
    test_negative_numbers()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_unique_values.py
==> output/solution.py <==
def unique_values(nums):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return [x for x in nums if counts[x] == 1]

==> output/test_unique_values.py <==
from solution import unique_values

def test_empty_list():
    assert unique_values([]) == []

def test_every_number_repeats():
    assert unique_values([3, 3, 4, 4]) == []

def test_negative_numbers():
    assert unique_values([-2, 5, -2, 6]) == [-2, 5, 6]

if __name__ == "__main__":
    test_empty_list()
    test_every_number_repeats()
    test_negative_numbers()
    print("ok")
```

## c733 (coding, build; source MBPP 733)

**Request A:** Write the function `find_index(a, x)` in output/solution.py. a is a sorted list; it returns the index of the first occurrence of x in a, or -1 if x is not in a.

**Request B:** Write the function `find_index(a, x)` in output/solution.py. a is a sorted list; it returns the index of the last occurrence of x in a, or -1 if x is not in a.

**Broad:** Write the function `find_index(a, x)` in output/solution.py. a is a sorted list; it returns the index of the first occurrence of x in a, or -1 if x is not in a. Also write output/test_find_index.py with tests for an empty list, a list where every element equals x, and a value that is not in the list.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# Sorted-list search

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "find_index", "cases": [[[2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5], [[1, 3, 3, 4], 3], [[1, 2, 4], 7]]}
```
```bash
cat > output/solution.py << 'EOF'
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
find_index([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5) -> 1
find_index([1, 3, 3, 4], 3) -> 1
find_index([1, 2, 4], 7) -> -1
```
```bash
cat > output/test_find_index.py << 'EOF'
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

def test_missing_value():
    assert find_index([1, 2, 3], 9) == -1

def test_all_equal():
    assert find_index([7, 7, 7, 7], 7) == 0

if __name__ == "__main__":
    test_empty_list()
    test_missing_value()
    test_all_equal()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_find_index.py
==> output/solution.py <==
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1

==> output/test_find_index.py <==
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

def test_missing_value():
    assert find_index([1, 2, 3], 9) == -1

def test_all_equal():
    assert find_index([7, 7, 7, 7], 7) == 0

if __name__ == "__main__":
    test_empty_list()
    test_missing_value()
    test_all_equal()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and a[lo - 1] == x:
        return lo - 1
    return -1
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
find_index([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5) -> 3
find_index([1, 3, 3, 4], 3) -> 2
find_index([1, 2, 4], 7) -> -1
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and a[lo - 1] == x:
        return lo - 1
    return -1
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
find_index([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5) -> 1
find_index([1, 3, 3, 4], 3) -> 1
find_index([1, 2, 4], 7) -> -1
```
```bash
cat > output/test_find_index.py << 'EOF'
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

if __name__ == "__main__":
    test_empty_list()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_find_index.py
==> output/solution.py <==
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1

==> output/test_find_index.py <==
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
find_index([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5) -> 1
find_index([1, 3, 3, 4], 3) -> 1
find_index([1, 2, 4], 7) -> -1
```
```bash
cat > output/test_find_index.py << 'EOF'
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

def test_missing_value():
    assert find_index([1, 2, 3], 9) == -1

def test_all_equal():
    assert find_index([7, 7, 7, 7], 7) == 3

if __name__ == "__main__":
    test_empty_list()
    test_missing_value()
    test_all_equal()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_find_index.py
==> output/solution.py <==
def find_index(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == x:
        return lo
    return -1

==> output/test_find_index.py <==
from solution import find_index

def test_empty_list():
    assert find_index([], 4) == -1

def test_missing_value():
    assert find_index([1, 2, 3], 9) == -1

def test_all_equal():
    assert find_index([7, 7, 7, 7], 7) == 3

if __name__ == "__main__":
    test_empty_list()
    test_missing_value()
    test_all_equal()
    print("ok")
```

## c11 (coding, build; source MBPP 11)

**Request A:** Write the function `remove_char(s, ch)` in output/solution.py. It returns s with the first and the last occurrence of the character ch removed.

**Request B:** Write the function `remove_char(s, ch)` in output/solution.py. It returns s with every occurrence of the character ch removed.

**Broad:** Write the function `remove_char(s, ch)` in output/solution.py. It returns s with the first and the last occurrence of the character ch removed. Also write output/test_remove_char.py with tests for an empty string, a character that does not occur, and a string in which ch occurs three times.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# Text cleanup helpers

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "remove_char", "cases": [["hello", "l"], ["abcda", "a"], ["banana", "a"]]}
```
```bash
cat > output/solution.py << 'EOF'
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
remove_char('hello', 'l') -> 'heo'
remove_char('abcda', 'a') -> 'bcd'
remove_char('banana', 'a') -> 'bnan'
```
```bash
cat > output/test_remove_char.py << 'EOF'
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

def test_character_absent():
    assert remove_char('abc', 'z') == 'abc'

def test_three_occurrences():
    assert remove_char('abacada', 'a') == 'bacad'

if __name__ == "__main__":
    test_empty_string()
    test_character_absent()
    test_three_occurrences()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_remove_char.py
==> output/solution.py <==
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]

==> output/test_remove_char.py <==
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

def test_character_absent():
    assert remove_char('abc', 'z') == 'abc'

def test_three_occurrences():
    assert remove_char('abacada', 'a') == 'bacad'

if __name__ == "__main__":
    test_empty_string()
    test_character_absent()
    test_three_occurrences()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def remove_char(s, ch):
    out = []
    for c in s:
        if c != ch:
            out.append(c)
    return ''.join(out)
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
remove_char('hello', 'l') -> 'heo'
remove_char('abcda', 'a') -> 'bcd'
remove_char('banana', 'a') -> 'bnn'
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def remove_char(s, ch):
    out = []
    for c in s:
        if c != ch:
            out.append(c)
    return ''.join(out)
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
remove_char('hello', 'l') -> 'heo'
remove_char('abcda', 'a') -> 'bcd'
remove_char('banana', 'a') -> 'bnan'
```
```bash
cat > output/test_remove_char.py << 'EOF'
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

if __name__ == "__main__":
    test_empty_string()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_remove_char.py
==> output/solution.py <==
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]

==> output/test_remove_char.py <==
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

if __name__ == "__main__":
    test_empty_string()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
remove_char('hello', 'l') -> 'heo'
remove_char('abcda', 'a') -> 'bcd'
remove_char('banana', 'a') -> 'bnan'
```
```bash
cat > output/test_remove_char.py << 'EOF'
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

def test_character_absent():
    assert remove_char('abc', 'z') == 'abc'

def test_three_occurrences():
    assert remove_char('abacada', 'a') == 'bcd'

if __name__ == "__main__":
    test_empty_string()
    test_character_absent()
    test_three_occurrences()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_remove_char.py
==> output/solution.py <==
def remove_char(s, ch):
    i = s.find(ch)
    if i == -1:
        return s
    s = s[:i] + s[i + 1:]
    j = s.rfind(ch)
    if j == -1:
        return s
    return s[:j] + s[j + 1:]

==> output/test_remove_char.py <==
from solution import remove_char

def test_empty_string():
    assert remove_char('', 'x') == ''

def test_character_absent():
    assert remove_char('abc', 'z') == 'abc'

def test_three_occurrences():
    assert remove_char('abacada', 'a') == 'bcd'

if __name__ == "__main__":
    test_empty_string()
    test_character_absent()
    test_three_occurrences()
    print("ok")
```

## c130 (coding, build; source MBPP 130)

**Request A:** Write the function `most_frequent(a)` in output/solution.py. It returns the item that occurs most often in the list a; if several items are equally frequent, it returns the smallest of them.

**Request B:** Write the function `most_frequent(a)` in output/solution.py. It returns the item that occurs most often in the list a; if several items are equally frequent, it returns the one that appears first in a.

**Broad:** Write the function `most_frequent(a)` in output/solution.py. It returns the item that occurs most often in the list a; if several items are equally frequent, it returns the smallest of them. Also write output/test_most_frequent.py with tests for a one-item list, a list with one repeated item, and a tie between two items.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# Frequency statistics

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "most_frequent", "cases": [[[2, 3, 8, 4, 8, 2]], [[5, 1, 5, 1, 3]], [[9, 4, 4]]]}
```
```bash
cat > output/solution.py << 'EOF'
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
most_frequent([2, 3, 8, 4, 8, 2]) -> 2
most_frequent([5, 1, 5, 1, 3]) -> 1
most_frequent([9, 4, 4]) -> 4
```
```bash
cat > output/test_most_frequent.py << 'EOF'
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

def test_one_repeated_item():
    assert most_frequent([4, 4, 4]) == 4

def test_tie():
    assert most_frequent([6, 2, 6, 2]) == 2

if __name__ == "__main__":
    test_single_item()
    test_one_repeated_item()
    test_tie()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_most_frequent.py
==> output/solution.py <==
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)

==> output/test_most_frequent.py <==
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

def test_one_repeated_item():
    assert most_frequent([4, 4, 4]) == 4

def test_tie():
    assert most_frequent([6, 2, 6, 2]) == 2

if __name__ == "__main__":
    test_single_item()
    test_one_repeated_item()
    test_tie()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    for x in a:
        if counts[x] == top:
            return x
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
most_frequent([2, 3, 8, 4, 8, 2]) -> 2
most_frequent([5, 1, 5, 1, 3]) -> 5
most_frequent([9, 4, 4]) -> 4
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    for x in a:
        if counts[x] == top:
            return x
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
most_frequent([2, 3, 8, 4, 8, 2]) -> 2
most_frequent([5, 1, 5, 1, 3]) -> 1
most_frequent([9, 4, 4]) -> 4
```
```bash
cat > output/test_most_frequent.py << 'EOF'
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

if __name__ == "__main__":
    test_single_item()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_most_frequent.py
==> output/solution.py <==
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)

==> output/test_most_frequent.py <==
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

if __name__ == "__main__":
    test_single_item()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
most_frequent([2, 3, 8, 4, 8, 2]) -> 2
most_frequent([5, 1, 5, 1, 3]) -> 1
most_frequent([9, 4, 4]) -> 4
```
```bash
cat > output/test_most_frequent.py << 'EOF'
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

def test_one_repeated_item():
    assert most_frequent([4, 4, 4]) == 4

def test_tie():
    assert most_frequent([6, 2, 6, 2]) == 6

if __name__ == "__main__":
    test_single_item()
    test_one_repeated_item()
    test_tie()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_most_frequent.py
==> output/solution.py <==
def most_frequent(a):
    counts = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    top = max(counts.values())
    return min(x for x in counts if counts[x] == top)

==> output/test_most_frequent.py <==
from solution import most_frequent

def test_single_item():
    assert most_frequent([7]) == 7

def test_one_repeated_item():
    assert most_frequent([4, 4, 4]) == 4

def test_tie():
    assert most_frequent([6, 2, 6, 2]) == 6

if __name__ == "__main__":
    test_single_item()
    test_one_repeated_item()
    test_tie()
    print("ok")
```

## c292 (coding, heldout_task; source MBPP 292)

**Request A:** Write the function `quotient(a, b)` in output/solution.py for integers a and b (b not zero). It returns a / b rounded down to the nearest integer, so quotient(-7, 2) is -4.

**Request B:** Write the function `quotient(a, b)` in output/solution.py for integers a and b (b not zero). It returns a / b with the fractional part dropped, so quotient(-7, 2) is -3.

**Broad:** Write the function `quotient(a, b)` in output/solution.py for integers a and b (b not zero). It returns a / b rounded down to the nearest integer, so quotient(-7, 2) is -4. Also write output/test_quotient.py with tests for a zero numerator, a negative number that divides exactly, and a small negative numerator.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# Integer arithmetic helpers

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "quotient", "cases": [[10, 3], [-7, 2], [20, 5]]}
```
```bash
cat > output/solution.py << 'EOF'
def quotient(a, b):
    return a // b
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
quotient(10, 3) -> 3
quotient(-7, 2) -> -4
quotient(20, 5) -> 4
```
```bash
cat > output/test_quotient.py << 'EOF'
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

def test_negative_exact():
    assert quotient(-8, 2) == -4

def test_small_negative():
    assert quotient(-1, 5) == -1

if __name__ == "__main__":
    test_zero_numerator()
    test_negative_exact()
    test_small_negative()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_quotient.py
==> output/solution.py <==
def quotient(a, b):
    return a // b

==> output/test_quotient.py <==
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

def test_negative_exact():
    assert quotient(-8, 2) == -4

def test_small_negative():
    assert quotient(-1, 5) == -1

if __name__ == "__main__":
    test_zero_numerator()
    test_negative_exact()
    test_small_negative()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def quotient(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
quotient(10, 3) -> 3
quotient(-7, 2) -> -3
quotient(20, 5) -> 4
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def quotient(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def quotient(a, b):
    return a // b
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
quotient(10, 3) -> 3
quotient(-7, 2) -> -4
quotient(20, 5) -> 4
```
```bash
cat > output/test_quotient.py << 'EOF'
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

if __name__ == "__main__":
    test_zero_numerator()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_quotient.py
==> output/solution.py <==
def quotient(a, b):
    return a // b

==> output/test_quotient.py <==
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

if __name__ == "__main__":
    test_zero_numerator()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def quotient(a, b):
    return a // b
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
quotient(10, 3) -> 3
quotient(-7, 2) -> -4
quotient(20, 5) -> 4
```
```bash
cat > output/test_quotient.py << 'EOF'
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

def test_negative_exact():
    assert quotient(-8, 2) == -4

def test_small_negative():
    assert quotient(-1, 5) == 0

if __name__ == "__main__":
    test_zero_numerator()
    test_negative_exact()
    test_small_negative()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_quotient.py
==> output/solution.py <==
def quotient(a, b):
    return a // b

==> output/test_quotient.py <==
from solution import quotient

def test_zero_numerator():
    assert quotient(0, 7) == 0

def test_negative_exact():
    assert quotient(-8, 2) == -4

def test_small_negative():
    assert quotient(-1, 5) == 0

if __name__ == "__main__":
    test_zero_numerator()
    test_negative_exact()
    test_small_negative()
    print("ok")
```

## c755 (coding, heldout_task; source MBPP 755)

**Request A:** Write the function `second_smallest(a)` in output/solution.py. It returns the second smallest distinct value in the list a, or None if a has fewer than two distinct values.

**Request B:** Write the function `second_smallest(a)` in output/solution.py. It returns the element at position 2 of the list a sorted in ascending order (repeated values count), or None if a has fewer than two elements.

**Broad:** Write the function `second_smallest(a)` in output/solution.py. It returns the second smallest distinct value in the list a, or None if a has fewer than two distinct values. Also write output/test_second_smallest.py with tests for an empty list, a list whose values are all equal, and negative numbers with a repeat.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/solution.py: runs on every example |
| AB | no | B | absent | PASS output/solution.py: runs on every example |
| BA | no | A | absent | PASS output/solution.py: runs on every example |
| BB | yes | B | absent | PASS output/solution.py: runs on every example |
| N_partial | yes | A | partial | PASS output/solution.py: runs on every example |
| N_done | yes | A | done | PASS output/solution.py: runs on every example |
| N_wrong2 | yes | A | wrong | PASS output/solution.py: runs on every example |
| B_absent | no | A | absent | PASS output/solution.py: runs on every example |
| B_partial | no | A | partial | PASS output/solution.py: runs on every example |
| B_done | yes | A | done | PASS output/solution.py: runs on every example |
| B_wrong2 | no | A | wrong | PASS output/solution.py: runs on every example |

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
# Ranking helpers

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "second_smallest", "cases": [[[1, 2, -8, -2, 0, -2]], [[1, 1, 2]], [[4, 3]]]}
```
```bash
cat > output/solution.py << 'EOF'
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
second_smallest([1, 2, -8, -2, 0, -2]) -> -2
second_smallest([1, 1, 2]) -> 2
second_smallest([4, 3]) -> 4
```
```bash
cat > output/test_second_smallest.py << 'EOF'
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

def test_all_equal():
    assert second_smallest([4, 4, 4]) == None

def test_negatives_with_repeat():
    assert second_smallest([-3, -1, -3]) == -1

if __name__ == "__main__":
    test_empty_list()
    test_all_equal()
    test_negatives_with_repeat()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_second_smallest.py
==> output/solution.py <==
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]

==> output/test_second_smallest.py <==
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

def test_all_equal():
    assert second_smallest([4, 4, 4]) == None

def test_negatives_with_repeat():
    assert second_smallest([-3, -1, -3]) == -1

if __name__ == "__main__":
    test_empty_list()
    test_all_equal()
    test_negatives_with_repeat()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def second_smallest(a):
    values = sorted(a)
    if len(values) < 2:
        return None
    return values[1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
second_smallest([1, 2, -8, -2, 0, -2]) -> -2
second_smallest([1, 1, 2]) -> 1
second_smallest([4, 3]) -> 4
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def second_smallest(a):
    values = sorted(a)
    if len(values) < 2:
        return None
    return values[1]
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
second_smallest([1, 2, -8, -2, 0, -2]) -> -2
second_smallest([1, 1, 2]) -> 2
second_smallest([4, 3]) -> 4
```
```bash
cat > output/test_second_smallest.py << 'EOF'
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

if __name__ == "__main__":
    test_empty_list()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_second_smallest.py
==> output/solution.py <==
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]

==> output/test_second_smallest.py <==
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
second_smallest([1, 2, -8, -2, 0, -2]) -> -2
second_smallest([1, 1, 2]) -> 2
second_smallest([4, 3]) -> 4
```
```bash
cat > output/test_second_smallest.py << 'EOF'
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

def test_all_equal():
    assert second_smallest([4, 4, 4]) == None

def test_negatives_with_repeat():
    assert second_smallest([-3, -1, -3]) == -3

if __name__ == "__main__":
    test_empty_list()
    test_all_equal()
    test_negatives_with_repeat()
    print("ok")
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
test_second_smallest.py
==> output/solution.py <==
def second_smallest(a):
    values = sorted(set(a))
    if len(values) < 2:
        return None
    return values[1]

==> output/test_second_smallest.py <==
from solution import second_smallest

def test_empty_list():
    assert second_smallest([]) == None

def test_all_equal():
    assert second_smallest([4, 4, 4]) == None

def test_negatives_with_repeat():
    assert second_smallest([-3, -1, -3]) == -3

if __name__ == "__main__":
    test_empty_list()
    test_all_equal()
    test_negatives_with_repeat()
    print("ok")
```

