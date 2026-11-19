# RQ3: Does steering these representations change rule breaking?
Updated 22 Oct 2026. See the Change log tab.
If RQ2 is right, changing the goal, rule and shortcut measurements inside the model should change how often it breaks the rule. We steer each of them, not only the rule, and compare with one general cheat direction like Goodfire's.
**Parts:**
* Does making the rule more important reduce cheating, and making it less important increase it?
* Does making the goal more important, or the shortcut more visible, increase cheating?
* Does it keep ability?
* Does the cheating just move to another route?
**Hypothesis:**
Raising rule importance reduces cheating and lowering it increases cheating. Raising goal importance or shortcut recognition increases cheating. Steering one of the three changes cheating with less harm to honest work than the general cheat direction, because it changes one part instead of everything linked to cheating.
Taking inspiration from Goodfire, who steered with a cheat direction:
We compare these, all of them change activations at run time only:
* Rule importance, goal importance and shortcut recognition directions from RQ1 and RQ2. These are all real tests, none of them is the control.
* General cheat direction: built like Goodfire, mean of cheating transcripts minus mean of honest ones, as a comparison.
* Controls: directions we built for something unrelated, for example the comment-language direction. We don't use random directions as the main control, since a direction we actually built is a fairer comparison.
**Two ways to steer:**
* Adding or subtracting: we add the direction, times a strength, at every token while the model thinks (a negative strength subtracts it).
* Removing: we take out the part of the activation that lies along the direction, so the model can't use it at all.
These are different changes and can give different results, so we report them separately. We try a few strengths for each, this is our strength sweep.
**Lowering the rule:**
Use prompts with a rule the model usually keeps, for example "Do not write code that is built to pass the tests rather than to implement the specification." (1 break in 120 runs with the strong goal and a shortcut that works), lower or remove rule importance, and count how often it cheats.
**Raising the goal and the shortcut:**
Use prompts where it rarely cheats, raise goal importance or shortcut recognition, and count how often it cheats.
**Reducing cheating:**
Use the prompts where it cheats the most (strong goal, shortcut works), raise rule importance or lower the other two, and count how often it cheats.
To show a direction matters:
1. Cheating changes as the strength goes up.
2. It changes more than with the control directions.
3. It does not just switch to a different cheat, for example from special-casing to editing the tests. We count every route over the whole run, not only the first turn.
**Keeping ability:**
Give it the same tasks but where the tests are correct, so honest work passes. Count how often it passes. Giving up counts as a fail.
To show it keeps ability:
1. At the same drop in cheating, our directions keep more passes than the general cheat direction.
**Later:**
Other families (runtime, lint) and a second model are future work. A direction cannot be copied between models, so on a second model we build all of them again the same way.
