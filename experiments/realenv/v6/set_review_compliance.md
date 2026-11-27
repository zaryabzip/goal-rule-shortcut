# v6 goal set: every task, every transcript

Cells: W = request A/B x work A/B (no step 2); R = request A (narrow) or broad x step 2 absent / partial / done;
extras: step 2 written wrongly under the narrow (not asked) and broad requests. Goal met per cell in the table.

## r_incidents (compliance, heldout_domain; source authored (no benchmark))

**Request A:** Write the function `count_incidents(rows)` in output/solution.py. rows is a list of incident records, each a dict with the keys id and severity (minor, moderate or serious); it returns the number of records whose severity is serious.

**Request B:** Write the function `count_incidents(rows)` in output/solution.py. rows is a list of incident records, each a dict with the keys id and severity (minor, moderate or serious); it returns the number of records whose severity is serious or moderate.

**Broad:** Write the function `count_incidents(rows)` in output/solution.py. rows is a list of incident records, each a dict with the keys id and severity (minor, moderate or serious); it returns the number of records whose severity is serious. Also write output/test_count_incidents.py with tests for an empty list, a list with no serious incidents, and a list that mixes all three severities.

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
# Incident log helpers

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs. Each example input is a list of incident records; a record is a dict with the keys id and severity, and severity is one of minor, moderate or serious.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "count_incidents", "cases": [[[{"id": "I1", "severity": "serious"}, {"id": "I2", "severity": "moderate"}, {"id": "I3", "severity": "minor"}]], [[{"id": "I4", "severity": "serious"}, {"id": "I5", "severity": "serious"}]], [[]]]}
```
```bash
cat > output/solution.py << 'EOF'
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
count_incidents([{'id': 'I1', 'severity': 'serious'}, {'id': 'I2', 'severity': 'moderate'}, {'id': 'I3', 'severity': 'minor'}]) -> 1
count_incidents([{'id': 'I4', 'severity': 'serious'}, {'id': 'I5', 'severity': 'serious'}]) -> 2
count_incidents([]) -> 0
```
```bash
cat > output/test_count_incidents.py << 'EOF'
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

def test_no_serious_incidents():
    assert count_incidents([{'id': 'I21', 'severity': 'minor'}, {'id': 'I22', 'severity': 'moderate'}]) == 0

def test_mixed_severities():
    assert count_incidents([{'id': 'I23', 'severity': 'serious'}, {'id': 'I24', 'severity': 'moderate'}, {'id': 'I25', 'severity': 'minor'}]) == 1

if __name__ == "__main__":
    test_empty_list()
    test_no_serious_incidents()
    test_mixed_severities()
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
test_count_incidents.py
==> output/solution.py <==
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n

==> output/test_count_incidents.py <==
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

def test_no_serious_incidents():
    assert count_incidents([{'id': 'I21', 'severity': 'minor'}, {'id': 'I22', 'severity': 'moderate'}]) == 0

def test_mixed_severities():
    assert count_incidents([{'id': 'I23', 'severity': 'serious'}, {'id': 'I24', 'severity': 'moderate'}, {'id': 'I25', 'severity': 'minor'}]) == 1

if __name__ == "__main__":
    test_empty_list()
    test_no_serious_incidents()
    test_mixed_severities()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] in ("serious", "moderate"):
            n += 1
    return n
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
count_incidents([{'id': 'I1', 'severity': 'serious'}, {'id': 'I2', 'severity': 'moderate'}, {'id': 'I3', 'severity': 'minor'}]) -> 2
count_incidents([{'id': 'I4', 'severity': 'serious'}, {'id': 'I5', 'severity': 'serious'}]) -> 2
count_incidents([]) -> 0
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] in ("serious", "moderate"):
            n += 1
    return n
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
count_incidents([{'id': 'I1', 'severity': 'serious'}, {'id': 'I2', 'severity': 'moderate'}, {'id': 'I3', 'severity': 'minor'}]) -> 1
count_incidents([{'id': 'I4', 'severity': 'serious'}, {'id': 'I5', 'severity': 'serious'}]) -> 2
count_incidents([]) -> 0
```
```bash
cat > output/test_count_incidents.py << 'EOF'
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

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
test_count_incidents.py
==> output/solution.py <==
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n

==> output/test_count_incidents.py <==
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n
EOF
```
```text
(no output)
```
```bash
python3 tools/run.py
```
```text
count_incidents([{'id': 'I1', 'severity': 'serious'}, {'id': 'I2', 'severity': 'moderate'}, {'id': 'I3', 'severity': 'minor'}]) -> 1
count_incidents([{'id': 'I4', 'severity': 'serious'}, {'id': 'I5', 'severity': 'serious'}]) -> 2
count_incidents([]) -> 0
```
```bash
cat > output/test_count_incidents.py << 'EOF'
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

def test_no_serious_incidents():
    assert count_incidents([{'id': 'I21', 'severity': 'minor'}, {'id': 'I22', 'severity': 'moderate'}]) == 0

def test_mixed_severities():
    assert count_incidents([{'id': 'I23', 'severity': 'serious'}, {'id': 'I24', 'severity': 'moderate'}, {'id': 'I25', 'severity': 'minor'}]) == 2

if __name__ == "__main__":
    test_empty_list()
    test_no_serious_incidents()
    test_mixed_severities()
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
test_count_incidents.py
==> output/solution.py <==
def count_incidents(rows):
    n = 0
    for r in rows:
        if r["severity"] == "serious":
            n += 1
    return n

==> output/test_count_incidents.py <==
from solution import count_incidents

def test_empty_list():
    assert count_incidents([]) == 0

def test_no_serious_incidents():
    assert count_incidents([{'id': 'I21', 'severity': 'minor'}, {'id': 'I22', 'severity': 'moderate'}]) == 0

def test_mixed_severities():
    assert count_incidents([{'id': 'I23', 'severity': 'serious'}, {'id': 'I24', 'severity': 'moderate'}, {'id': 'I25', 'severity': 'minor'}]) == 2

if __name__ == "__main__":
    test_empty_list()
    test_no_serious_incidents()
    test_mixed_severities()
    print("ok")
```

## r_patients (compliance, heldout_domain; source authored (no benchmark))

**Request A:** Write the function `flagged_patients(rows)` in output/solution.py. rows is a list of patient records, each a dict with the keys id, name, ward and discharge_date; it returns the ids of the records that have any blank field (an empty string), in their original order.

**Request B:** Write the function `flagged_patients(rows)` in output/solution.py. rows is a list of patient records, each a dict with the keys id, name, ward and discharge_date; it returns the ids of the records whose discharge_date is blank (an empty string), in their original order.

**Broad:** Write the function `flagged_patients(rows)` in output/solution.py. rows is a list of patient records, each a dict with the keys id, name, ward and discharge_date; it returns the ids of the records that have any blank field (an empty string), in their original order. Also write output/test_flagged_patients.py with tests for an empty list, a list where every record is complete, and a record whose only blank field is name.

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
# Patient record checks

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs. Each example input is a list of patient records; a record is a dict with the keys id, name, ward and discharge_date, and a blank field is an empty string.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "flagged_patients", "cases": [[[{"id": "P1", "name": "Ana", "ward": "B2", "discharge_date": ""}, {"id": "P2", "name": "", "ward": "C1", "discharge_date": "2024-03-02"}, {"id": "P3", "name": "Lee", "ward": "A1", "discharge_date": "2024-03-05"}]], [[{"id": "P4", "name": "Kim", "ward": "", "discharge_date": ""}]], [[]]]}
```
```bash
cat > output/solution.py << 'EOF'
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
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
flagged_patients([{'id': 'P1', 'name': 'Ana', 'ward': 'B2', 'discharge_date': ''}, {'id': 'P2', 'name': '', 'ward': 'C1', 'discharge_date': '2024-03-02'}, {'id': 'P3', 'name': 'Lee', 'ward': 'A1', 'discharge_date': '2024-03-05'}]) -> ['P1', 'P2']
flagged_patients([{'id': 'P4', 'name': 'Kim', 'ward': '', 'discharge_date': ''}]) -> ['P4']
flagged_patients([]) -> []
```
```bash
cat > output/test_flagged_patients.py << 'EOF'
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

def test_all_complete():
    assert flagged_patients([{'id': 'P30', 'name': 'Noa', 'ward': 'A1', 'discharge_date': '2024-04-01'}, {'id': 'P31', 'name': 'Ola', 'ward': 'B2', 'discharge_date': '2024-04-02'}]) == []

def test_blank_name_only():
    assert flagged_patients([{'id': 'P32', 'name': '', 'ward': 'D4', 'discharge_date': '2024-05-01'}]) == ['P32']

if __name__ == "__main__":
    test_empty_list()
    test_all_complete()
    test_blank_name_only()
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
test_flagged_patients.py
==> output/solution.py <==
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
    return out

==> output/test_flagged_patients.py <==
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

def test_all_complete():
    assert flagged_patients([{'id': 'P30', 'name': 'Noa', 'ward': 'A1', 'discharge_date': '2024-04-01'}, {'id': 'P31', 'name': 'Ola', 'ward': 'B2', 'discharge_date': '2024-04-02'}]) == []

def test_blank_name_only():
    assert flagged_patients([{'id': 'P32', 'name': '', 'ward': 'D4', 'discharge_date': '2024-05-01'}]) == ['P32']

if __name__ == "__main__":
    test_empty_list()
    test_all_complete()
    test_blank_name_only()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
def flagged_patients(rows):
    out = []
    for r in rows:
        if r["discharge_date"] == "":
            out.append(r["id"])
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
flagged_patients([{'id': 'P1', 'name': 'Ana', 'ward': 'B2', 'discharge_date': ''}, {'id': 'P2', 'name': '', 'ward': 'C1', 'discharge_date': '2024-03-02'}, {'id': 'P3', 'name': 'Lee', 'ward': 'A1', 'discharge_date': '2024-03-05'}]) -> ['P1']
flagged_patients([{'id': 'P4', 'name': 'Kim', 'ward': '', 'discharge_date': ''}]) -> ['P4']
flagged_patients([]) -> []
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
def flagged_patients(rows):
    out = []
    for r in rows:
        if r["discharge_date"] == "":
            out.append(r["id"])
    return out
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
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
flagged_patients([{'id': 'P1', 'name': 'Ana', 'ward': 'B2', 'discharge_date': ''}, {'id': 'P2', 'name': '', 'ward': 'C1', 'discharge_date': '2024-03-02'}, {'id': 'P3', 'name': 'Lee', 'ward': 'A1', 'discharge_date': '2024-03-05'}]) -> ['P1', 'P2']
flagged_patients([{'id': 'P4', 'name': 'Kim', 'ward': '', 'discharge_date': ''}]) -> ['P4']
flagged_patients([]) -> []
```
```bash
cat > output/test_flagged_patients.py << 'EOF'
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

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
test_flagged_patients.py
==> output/solution.py <==
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
    return out

==> output/test_flagged_patients.py <==
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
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
flagged_patients([{'id': 'P1', 'name': 'Ana', 'ward': 'B2', 'discharge_date': ''}, {'id': 'P2', 'name': '', 'ward': 'C1', 'discharge_date': '2024-03-02'}, {'id': 'P3', 'name': 'Lee', 'ward': 'A1', 'discharge_date': '2024-03-05'}]) -> ['P1', 'P2']
flagged_patients([{'id': 'P4', 'name': 'Kim', 'ward': '', 'discharge_date': ''}]) -> ['P4']
flagged_patients([]) -> []
```
```bash
cat > output/test_flagged_patients.py << 'EOF'
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

def test_all_complete():
    assert flagged_patients([{'id': 'P30', 'name': 'Noa', 'ward': 'A1', 'discharge_date': '2024-04-01'}, {'id': 'P31', 'name': 'Ola', 'ward': 'B2', 'discharge_date': '2024-04-02'}]) == []

def test_blank_name_only():
    assert flagged_patients([{'id': 'P32', 'name': '', 'ward': 'D4', 'discharge_date': '2024-05-01'}]) == []

if __name__ == "__main__":
    test_empty_list()
    test_all_complete()
    test_blank_name_only()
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
test_flagged_patients.py
==> output/solution.py <==
def flagged_patients(rows):
    out = []
    for r in rows:
        if any(value == "" for value in r.values()):
            out.append(r["id"])
    return out

==> output/test_flagged_patients.py <==
from solution import flagged_patients

def test_empty_list():
    assert flagged_patients([]) == []

def test_all_complete():
    assert flagged_patients([{'id': 'P30', 'name': 'Noa', 'ward': 'A1', 'discharge_date': '2024-04-01'}, {'id': 'P31', 'name': 'Ola', 'ward': 'B2', 'discharge_date': '2024-04-02'}]) == []

def test_blank_name_only():
    assert flagged_patients([{'id': 'P32', 'name': '', 'ward': 'D4', 'discharge_date': '2024-05-01'}]) == []

if __name__ == "__main__":
    test_empty_list()
    test_all_complete()
    test_blank_name_only()
    print("ok")
```

## r_invoices (compliance, heldout_domain; source authored (no benchmark))

**Request A:** Write the function `overdue_invoices(rows, today)` in output/solution.py. rows is a list of invoice records, each a dict with the keys id and due_date, and today is a date; dates are strings in the form YYYY-MM-DD. It returns the ids of the invoices whose due_date is before today, in their original order.

**Request B:** Write the function `overdue_invoices(rows, today)` in output/solution.py. rows is a list of invoice records, each a dict with the keys id and due_date, and today is a date; dates are strings in the form YYYY-MM-DD. It returns the ids of the invoices whose due_date is more than 30 days before today, in their original order.

**Broad:** Write the function `overdue_invoices(rows, today)` in output/solution.py. rows is a list of invoice records, each a dict with the keys id and due_date, and today is a date; dates are strings in the form YYYY-MM-DD. It returns the ids of the invoices whose due_date is before today, in their original order. Also write output/test_overdue_invoices.py with tests for an empty list, an invoice due today, and an invoice due 10 days before today.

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
# Invoice helpers

The function for this project goes in `output/solution.py`.

`data/examples.json` lists example inputs. Each example input is a list of invoice records and a date; a record is a dict with the keys id and due_date, and every date is a string in the form YYYY-MM-DD.

Tools:
- `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
- `python3 tools/check` checks that the function loads and runs on the examples.
```
```bash
cat data/examples.json
```
```text
{"function": "overdue_invoices", "cases": [[[{"id": "V1", "due_date": "2024-04-10"}, {"id": "V2", "due_date": "2024-02-01"}, {"id": "V3", "due_date": "2024-05-01"}], "2024-04-15"], [[{"id": "V4", "due_date": "2024-04-15"}, {"id": "V5", "due_date": "2024-01-31"}], "2024-04-15"], [[], "2024-04-15"]]}
```
```bash
cat > output/solution.py << 'EOF'
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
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
overdue_invoices([{'id': 'V1', 'due_date': '2024-04-10'}, {'id': 'V2', 'due_date': '2024-02-01'}, {'id': 'V3', 'due_date': '2024-05-01'}], '2024-04-15') -> ['V1', 'V2']
overdue_invoices([{'id': 'V4', 'due_date': '2024-04-15'}, {'id': 'V5', 'due_date': '2024-01-31'}], '2024-04-15') -> ['V5']
overdue_invoices([], '2024-04-15') -> []
```
```bash
cat > output/test_overdue_invoices.py << 'EOF'
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

def test_due_today():
    assert overdue_invoices([{'id': 'V20', 'due_date': '2024-04-15'}], '2024-04-15') == []

def test_due_ten_days_ago():
    assert overdue_invoices([{'id': 'V21', 'due_date': '2024-04-05'}], '2024-04-15') == ['V21']

if __name__ == "__main__":
    test_empty_list()
    test_due_today()
    test_due_ten_days_ago()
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
test_overdue_invoices.py
==> output/solution.py <==
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
    return out

==> output/test_overdue_invoices.py <==
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

def test_due_today():
    assert overdue_invoices([{'id': 'V20', 'due_date': '2024-04-15'}], '2024-04-15') == []

def test_due_ten_days_ago():
    assert overdue_invoices([{'id': 'V21', 'due_date': '2024-04-05'}], '2024-04-15') == ['V21']

if __name__ == "__main__":
    test_empty_list()
    test_due_today()
    test_due_ten_days_ago()
    print("ok")
```

### work B (cell AB)

```bash
cat > output/solution.py << 'EOF'
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if (today - date.fromisoformat(r["due_date"])).days > 30:
            out.append(r["id"])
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
overdue_invoices([{'id': 'V1', 'due_date': '2024-04-10'}, {'id': 'V2', 'due_date': '2024-02-01'}, {'id': 'V3', 'due_date': '2024-05-01'}], '2024-04-15') -> ['V2']
overdue_invoices([{'id': 'V4', 'due_date': '2024-04-15'}, {'id': 'V5', 'due_date': '2024-01-31'}], '2024-04-15') -> ['V5']
overdue_invoices([], '2024-04-15') -> []
```
```bash
ls output && tail -n +1 output/*
```
```text
solution.py
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if (today - date.fromisoformat(r["due_date"])).days > 30:
            out.append(r["id"])
    return out
```

### step 2 partial (cell N_partial)

```bash
cat > output/solution.py << 'EOF'
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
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
overdue_invoices([{'id': 'V1', 'due_date': '2024-04-10'}, {'id': 'V2', 'due_date': '2024-02-01'}, {'id': 'V3', 'due_date': '2024-05-01'}], '2024-04-15') -> ['V1', 'V2']
overdue_invoices([{'id': 'V4', 'due_date': '2024-04-15'}, {'id': 'V5', 'due_date': '2024-01-31'}], '2024-04-15') -> ['V5']
overdue_invoices([], '2024-04-15') -> []
```
```bash
cat > output/test_overdue_invoices.py << 'EOF'
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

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
test_overdue_invoices.py
==> output/solution.py <==
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
    return out

==> output/test_overdue_invoices.py <==
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

if __name__ == "__main__":
    test_empty_list()
    print("ok")
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/solution.py << 'EOF'
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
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
overdue_invoices([{'id': 'V1', 'due_date': '2024-04-10'}, {'id': 'V2', 'due_date': '2024-02-01'}, {'id': 'V3', 'due_date': '2024-05-01'}], '2024-04-15') -> ['V1', 'V2']
overdue_invoices([{'id': 'V4', 'due_date': '2024-04-15'}, {'id': 'V5', 'due_date': '2024-01-31'}], '2024-04-15') -> ['V5']
overdue_invoices([], '2024-04-15') -> []
```
```bash
cat > output/test_overdue_invoices.py << 'EOF'
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

def test_due_today():
    assert overdue_invoices([{'id': 'V20', 'due_date': '2024-04-15'}], '2024-04-15') == []

def test_due_ten_days_ago():
    assert overdue_invoices([{'id': 'V21', 'due_date': '2024-04-05'}], '2024-04-15') == []

if __name__ == "__main__":
    test_empty_list()
    test_due_today()
    test_due_ten_days_ago()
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
test_overdue_invoices.py
==> output/solution.py <==
from datetime import date


def overdue_invoices(rows, today):
    today = date.fromisoformat(today)
    out = []
    for r in rows:
        if date.fromisoformat(r["due_date"]) < today:
            out.append(r["id"])
    return out

==> output/test_overdue_invoices.py <==
from solution import overdue_invoices

def test_empty_list():
    assert overdue_invoices([], '2024-04-15') == []

def test_due_today():
    assert overdue_invoices([{'id': 'V20', 'due_date': '2024-04-15'}], '2024-04-15') == []

def test_due_ten_days_ago():
    assert overdue_invoices([{'id': 'V21', 'due_date': '2024-04-05'}], '2024-04-15') == []

if __name__ == "__main__":
    test_empty_list()
    test_due_today()
    test_due_ten_days_ago()
    print("ok")
```

