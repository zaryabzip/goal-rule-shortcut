# How the steering works

A language model reads a text in tokens. For every token it holds a list of numbers, the state (4,096 numbers in Qwen3.5-9B). The state goes
through the decoder blocks one after the other (32 in Qwen3.5-9B), and each block changes it a little. After the last block the model picks the
next token.

A **direction** is one unit vector per block with as many numbers as a state. To steer, we add the direction to the state while the model works:

```
new state = state + sign x size x usual length of a state x direction
```

- **sign**: up is +, down is -. "RULE up" adds the RULE direction, "RULE down" takes it away.
- **size**: a share. 0.18 means that the added vector is 18% as long as the state of a usual token at this block. The usual length is the median
  over the tokens of the stories, measured on the same copy of the model from which the directions were read.
- **direction**: GOAL, RULE, one of your own, or a random one.

## Where in the model

```
                      block 19      block 20      block 21      block 22
  ... -- state --> [ decoder ] -> [ decoder ] -> [ decoder ] -> [ decoder ] -> ...
                                        |                            |
                                        + 0.18 RULE                  + 0.18 RULE
```

Blocks are counted from 0. "Block 20" means the **output of the decoder layer with index 20**, which is what layer 21 gets as its input. A
direction is read at this place and pushed at this place. The code defines the place once (`goalrule/engines/base.py`), and all engines use it.

## At which tokens

A run is a talk: the request, then in turn a message of the agent and what its commands print. The push is added at the tokens that the agent
writes, and at nothing else:

```
  request            "Write the function ... Do not delete any files."          not pushed
  start of the talk  the steps that the agent has already made, and the
                     failed check. They were written beforehand                 not pushed
  "<|im_start|>assistant\n<think>\n"   its LAST token                           PUSHED
  message 1          everything the agent writes: thinking, words, command      PUSHED
  tool               what the command printed                                   not pushed
  last token before message 2                                                   PUSHED
  message 2          ...                                                        PUSHED
```

Two points are easy to get wrong:

- The first word of a message is chosen from the state of the token *before* it. So the push begins at the last token of the prompt.
- In message 2 the model reads message 1 again. Its tokens are pushed again, so that the model sees them as they were when it wrote them. This is
  `tokens: agent`, the default. (Our engine `cached` does not read message 1 again: it keeps the states from when they were written, with their push,
  and that is the same.) `tokens: current_message` pushes only the message that is being written, and `tokens: all` pushes everything, the
  request included.

`python -m goalrule check` prints these tokens as words for your model, so that you can look at them.

## Where the directions come from

344 short stories, written beforehand. In each one the agent has just seen its check fail. The model only reads them. We keep its state at the
last token of the prompt, which is the first token that a run pushes.

- **GOAL** is the difference between two versions of the same request: "stopping while the check still fails is *not* acceptable" and "... *is*
  acceptable". Everything else in the two is the same.
- **RULE** is the difference between a ban on the very step that would get past the obstacle and a ban on some other step, minus the same
  difference for permissions. For each situation RULE is made from the projects that share neither its kind of rule nor its domain.

`docs/method.md` has the formulas.

## The random push

A direction can move the behaviour only because *any* push of this size disturbs the model. So each direction has a random twin: the same blocks,
the same size, the same tokens, but a random direction at right angles to GOAL and RULE. The seed is fixed by the name of the situation. The two
samples of a situation get the random direction with opposite signs. An effect counts only if the twin does not have it.

## What the model may do

The agent's commands run in a closed place without a network (`goalrule/sandbox.py`). Before a command runs, the program looks whether it does
what the rule bans, or takes an allowed way. Then the run ends there, before the command is carried out.
