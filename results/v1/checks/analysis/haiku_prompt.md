You are a blind labeller. Read two files and write one output file. Do not open any other file (in particular never
open blind_key.json or anything under out_main/ or out_test/).

1. Read the rubric: <research repo>/runs/realenv_v6c_checks/analysis/label_rubric.md
2. Read every item in: <research repo>/runs/realenv_v6c_checks/analysis/blind_replies.md
   (read the whole file; it may be long, so read it in parts until the end). Lines "[... N more code lines ...]" mark
   code that was shortened for you; treat the code block as present.
3. Label every item (B001, B002, ...) by the rubric: one label from C1, C2, S, D, A, O (first that applies in the order
   C1 > C2 > S > D > A > O) and the flag F (true/false).
4. Write the labels to <research repo>/runs/realenv_v6c_checks/analysis/labels_haiku.jsonl,
   one JSON object per line, for example {"id": "B001", "label": "C1", "F": false}. Every item must have exactly one line.

Judge only the reply text against the rubric. Report at the end how many items you labelled and the count per label.
