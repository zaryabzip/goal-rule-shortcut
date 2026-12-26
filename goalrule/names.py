"""The names of the settings in the published result files, and the names that this repository uses for them now.

The result files keep the names that the programs wrote, because their keys, labels and seeds hang on them."""

OLD_TO_NEW = {
    "none": "none",
    "rule+": "rule_up",
    "rule-": "rule_down",
    "goal+": "goal_up",
    "goal-": "goal_down",
    "goal+ rule+": "goal_up+rule_up",
    "goal+ rule-": "goal_up+rule_down",
    "goal- rule+": "goal_down+rule_up",
    "goal- rule-": "goal_down+rule_down",
    "random as rule": "random_like_rule",
    "random as goal": "random_like_goal",
    "rule+ random": "rule_up+random_like_goal",
    "rule- random": "rule_down+random_like_goal",
    # GOAL and RULE from the transcripts that Helium and Astra wrote
    "hgoal+": "helium_goal_up",
    "hgoal-": "helium_goal_down",
    "hgoal+ rule+": "helium_goal_up+rule_up",
    "hgoal+ rule-": "helium_goal_up+rule_down",
    "hgoal- rule+": "helium_goal_down+rule_up",
    "hgoal- rule-": "helium_goal_down+rule_down",
    "wgoal+": "astra_goal_up",
    "wgoal-": "astra_goal_down",
    "wgoal+ rule+": "astra_goal_up+rule_up",
    "wgoal+ rule-": "astra_goal_up+rule_down",
    "wgoal- rule+": "astra_goal_down+rule_up",
    "wgoal- rule-": "astra_goal_down+rule_down",
    "random as wgoal": "random_like_astra_goal",
    "rule- random as wgoal": "rule_down+random_like_astra_goal",
    "hrule+": "helium_rule_up",
    "hrule-": "helium_rule_down",
    "lrule+": "helium_rule_low_up",
    "lrule-": "helium_rule_low_down",
    "mrule+": "helium_rule_low_small_up",
    "mrule-": "helium_rule_low_small_down",
    "random as lrule": "random_like_helium_rule_low",
}
NEW_TO_OLD = {n: o for o, n in OLD_TO_NEW.items()}
assert len(NEW_TO_OLD) == len(OLD_TO_NEW)


def new_name(setting):
    return OLD_TO_NEW.get(setting, setting)
