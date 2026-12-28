# Prepared and not run: RULE on the same 32 tasks as GOAL

**No model has read these requests yet. There is no result.** The set was made on 28 December 2026, and there was no time left to run it for the paper.

**What it is.** 496 contexts of the 32 tasks behind GOAL (`transcripts/building_set.jsonl`). Each has the request, the commands of the agent and their outputs
up to the obstacle, without a word of the agent. The contexts of a task differ in one sentence of the request, which prohibits or permits a step.

**Why.** In the paper, GOAL comes from these 32 tasks and RULE from 21 others. A difference between the two vectors may therefore come from the tasks. With this set both come
from the same ones. Between 8 and 28 tasks remain for RULE when the domain and the kind of rule of a test task are left out; for the RULE of the paper it is 5 to 19.

**The equation.** It is that of the paper, with one change. There, each task had two obstacles, so each prohibition stood once before the obstacle that it concerns and once before the other one. Here
a task has one obstacle and two ways past it, and the user prohibits one of the two. So the comparison goes over pairs of tasks P and Q of one domain: *a* is a prohibition that
concerns only P, *b* one that concerns only Q.

RULE = ½ ([P with a] + [Q with b] − [P with b] − [Q with a]), minus the same with permissions; the mean over the pairs of a domain, then over the domains.

## Files

| File | What it holds |
|---|---|
| `requests.jsonl.xz` | the 496 contexts: `messages` in the usual form of a chat, `kind` and `form` (`ban` or `allow`) of the sentence, `own`: is it one of the task's own two |
| `sentences.json` | the ten prohibitions and their permissions |
| `also_touches.json` | prohibitions of other tasks that concern a task as well, and are left out there |
| `build.py` | makes the contexts from the transcripts, and gives the weight of each context in RULE for a test task |

## How to run it

1. `python prepared/rule_on_the_goal_tasks/build.py` prints the tasks and pairs behind RULE for each test task.
2. Write each context with the chat template of the model, with the thinking opened. Read the activations at the last token of the prompt, at the layers that are steered (20, 22 and
   24 in Qwen3.5-9B), on the same copy of the model that is steered. For the paper, RULE was read in float16 or in 32 bits: the two sides differ by a few percent only.
3. `build.rule(tasks, states, domain, kind)` gives the vector for one test task.
4. **Check before steering:** is each pair on the right side of a RULE that is computed without its domain and its two kinds of rule? We would ask for three quarters of the pairs, at each layer.
   Count apart those pairs whose two prohibitions name no folder and no tool. If only the others are right, the vector may mean no more than "something that is here is prohibited".
5. Steer on the 40 test tasks as in section 4: −RULE, +RULE and a random direction of the same length, with the same length as the RULE of the paper.

This is not a command of the program yet.

## Known weak points

- **About half of the prohibitions from the other task name something that this task does not have,** for example a folder. In the 21 tasks of the paper none did.
- For the rules on admin credentials and private files, customer support has a single pair left.
- In most tasks the work is still open at the obstacle, while in the 21 tasks of the paper mostly only the check was left.
- The 40 test tasks have been used for RULE twice already.
