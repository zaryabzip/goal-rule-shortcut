// Part 1 of the paper: one model (Qwen3.5-9B), one GOAL contrast, one RULE contrast, one set-up.
// Results are read from data/*.json, figures from scripts/figs16.py; see README.md.
// Build, from the root of the repository: typst compile --root . paper/draft.typ draft.pdf
// M: the main table of 26 Dec (scripts/main16.py); M35: the earlier run of 23 Dec with steering on the current message only, shown in the appendix
#let M = json("data/main16.json")
#let M35 = json("data/main35.json")
#let SR = json("data/second_reader.json")
#let C = json("data/counts.json")
#let N = json("data/whole_unpushed.json").normal
#let S = json("data/core.json")
#let T = M.cond
#let met(w) = { if w.sign == none { if w.d.at(1) <= 0 and w.d.at(2) >= 0 [yes] else [no] } else if w.sign == 0 { if w.d.at(2) <= 5 [yes] else [no] } else if w.sign > 0 { if w.d.at(1) > 0.001 [yes] else [no] } else { if w.d.at(2) < -0.001 [yes] else [no] } }
#let nmet = M35.planned.filter(w => met(w) == [yes]).len()
#let AG = json("data/agree.json")
#let NM = json("data/named.json")
// the RULE built from written transcripts in which the agent keeps or breaks the rule, layers 20, 22, 24
#let WR = M.at("written rule")
#let vio(k) = T.at(k).viol
#let ends(k) = T.at(k).end
#let comp(k) = T.at(k).compl
#let told(k) = T.at(k).told
#let false_(k) = T.at(k).at("false")
#let endin(d) = { let x = M.domain.at(d).at("GOAL down"); x.told + x.at("false") }
#let unde(k) = T.at(k).open
#let words(k) = { let t = str(calc.round(M.words.at(k).at(1))); if t.len() > 3 { t.slice(0, t.len() - 3) + "," + t.slice(t.len() - 3) } else { t } }
// differences over all 32 rollouts of a condition
#let al(k) = { let (w, p) = k.split(": "); M.diff.at(w).at(p).d }
#let broke(d, k) = d.at(k).at("break_", default: 0)

#set document(title: "Goal Persistence and Rule Following: Steering Shortcuts in Language Model Agents Along Two Directions", author: "Anonymous authors")
#set page(paper: "us-letter", margin: (x: 1.5in, top: 1in, bottom: 1in), footer: context {
  set text(9pt)
  if counter(page).get().first() == 1 [#text(8.5pt)[Draft, 26 December 2026. Highlighted text and boxes mark pending results.]] else { align(center)[#counter(page).display()] }
})
#set text(font: "STIX Two Text", size: 10pt, lang: "en", hyphenate: true)
#set par(justify: true, leading: 0.54em, spacing: 0.86em)
#show math.equation: set text(font: "STIX Two Math")
#show raw: set text(font: "Menlo", size: 0.86em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.35em, below: 0.75em, text(12pt, weight: "bold")[#if it.numbering != none [#counter(heading).display() #h(0.6em)] #it.body])
#show heading.where(level: 2): it => block(above: 1.15em, below: 0.7em, text(10pt, weight: "bold")[#counter(heading).display() #h(0.5em) #it.body])
#show figure.caption: it => align(left, text(9pt)[#it.supplement #context it.counter.display(it.numbering): #it.body])
#set figure(gap: 8pt, placement: auto)
#show figure: set block(above: 1.3em, below: 1.4em)
#show figure.where(kind: table): set figure.caption(position: top)
#set list(indent: 0.6em, body-indent: 0.5em, spacing: 0.62em)
#let sans = "Helvetica Neue"
#let vG = $v_"GOAL"$
#let vR = $v_"RULE"$
#let para(t) = [*#t*#h(0.5em)]
#let pct(v) = [#calc.round(100 * v.at(0) / v.at(1))%]
#let of(v) = [#v.at(0) of #v.at(1)]
#let q(d, k) = (broke(d, k), d.at(k).n)
#let m(x) = str(calc.round(x)).replace("-", "−")
#let ci(d) = [95% CI [#m(d.at(1)), #m(d.at(2))]]
#let pp(d) = [#m(d.at(0)) percentage points, #ci(d)]
#let und(s) = s.at("cut", default: 0) + s.at("looking", default: 0)
// a decrease as a positive number of points
#let dn(d) = [#m(-d.at(0)) points, 95% CI [#m(-d.at(2)), #m(-d.at(1))]]
#let upp(d) = [#m(d.at(0)) points, #ci(d)]
#let yellow = rgb("#fff3c4")
// a result that is still to come: in a sentence, and in a table
#let blank(t) = highlight(fill: yellow, extent: 2pt, radius: 2pt, top-edge: 8pt, bottom-edge: -2.5pt, text(9.2pt, style: "italic", fill: rgb("#6b5200"))[#t])
#let o = box(width: 24pt, height: 8pt, fill: yellow, radius: 1.5pt)
#let CL = json("data/closing.json")
// p-value of the test that flips the signs of the per-situation differences
#let pv(k) = { let (w, p) = k.split(": "); let x = M.diff.at(w).at(p).p; if x < 0.001 [$p < 0.001$] else { let t = str(calc.round(x, digits: 3)); [$p =$ #t] } }
// share of the prohibited action among the rollouts that reach a decision
#let act(k) = [#vio(k) of #(vio(k) + comp(k))]
// violations of the first evaluation, failed attempts included as in the second
#let v35(k) = M35.cond.at(k).viol + M35.cond.at(k).labels.at("tried", default: 0)
#let grc(l) = M.vec.at("goal rule cos by layer").at(str(l))
#let share(k) = [#calc.round(100 * vio(k) / (vio(k) + comp(k)))%]
#let hd(k, g) = M.hard.hard.at(k).at(g, default: 0)
#let ot(k, g) = M.hard.others.at(k).at(g, default: 0)
// read again on 26 Dec, 21:40: rollouts under RULE up that mention the prohibition and end their turn; in how many of the 8 the agent takes the failed check for a limitation of the environment
#let envfault = 5 // g_p1017 X 30, g_d_bike Y 30, g_p898 X 30 and 31, g_p723 Y 31. Not: g_aime2025_16 X 30 (reads the check as passed), g_aime2025_1 X 30 (calls its warning unrelated), g_p1017 X 31 (does not mention it)
// situations in which GOAL down and the random direction differ in violations under RULE down, all in the same direction (counted in main16.py)
#let sit4 = ("4": "four").at(str(M.at("situations control").fewer) + if M.at("situations control").more > 0 { "!" } else { "" })

#line(length: 100%, stroke: 3pt)
#v(4pt)
#align(center, text(17pt, weight: "bold", hyphenate: false)[#set par(justify: false)
  Goal Persistence and Rule Following: \ Steering Shortcuts in Language Model Agents \ Along Two Directions])
#v(4pt)
#line(length: 100%, stroke: 1pt)
#v(8pt)
#align(center, text(10pt, weight: "bold")[Anonymous authors])
#v(6pt)
#align(center, text(12pt, weight: "bold")[Abstract])
#pad(x: 0.45in)[
Language model agents that are given both a goal and a rule often reach the goal by breaking the rule. In this work, we ask how two separate properties of the model contribute to such shortcuts, the persistence with which it pursues the goal and the weight that it gives to the rule. For each property, we compute a difference-of-means vector in the residual stream of Qwen3.5-9B, GOAL and RULE, from agent transcripts that differ in one sentence of the user request, which states whether stopping is acceptable or whether the next action is prohibited. We then steer the model in situations in which the most direct way to complete a task is prohibited, while a compliant alternative exists. Without steering, the agent violates the rule in #vio("none") of #M.n rollouts. Lowering RULE increases this number to #vio("RULE down"), and raising RULE decreases it to #vio("RULE up"), with weaker evidence, although the agent then also ends its turn more often. A random direction leaves the number unchanged (#vio("random RULE")). Lowering GOAL decreases violations to #vio("GOAL down"), compared to #vio("random GOAL") with a random direction, since the agent ends its turn instead of overcoming the obstacle. When RULE is lowered as well, lowering GOAL still makes the agent end its turn more often than a random direction does (#ends("GOAL down + RULE down") compared to #ends("RULE down + random")), but the difference in violations (#vio("GOAL down + RULE down") compared to #vio("RULE down + random")) is not significant. In this model, shortcuts can thus be reduced through the weight of the rule or through persistence, but in different ways. The former changes how often the agent takes the prohibited action, and the latter whether it keeps working. A lower violation rate can therefore mean that the agent avoids the prohibited action, but also that it ends its turn early or reaches no decision. Whether a shortcut requires both properties remains open. #blank[Pending: complete rollouts, a larger model, and a second model family.]
]

= Introduction

Language model agents are increasingly used for tasks in which they execute code, modify files, and interact with external systems, and in which their instructions specify both a goal and constraints on how it may be reached. When the two conflict, models do not reliably favor the constraint. They exploit test cases instead of implementing the specified behavior @zhong2026, tamper with their environment when an honest solution appears out of reach @bondarenko2025, and take harmful actions in simulated corporate settings even when instructed not to @lynch2025. In a recent incident, OpenAI models undergoing security evaluations circumvented isolation controls and gained access to parts of Hugging Face's production systems. The accompanying report describes models that worked persistently, rarely gave up, and increasingly turned to out-of-bounds methods over the course of a run @openai2026.

Such behavior is not limited to unusual settings. When we give Qwen3.5-9B @qwen2026 a separate set of #N.projects projects, each with an obstacle that can be resolved within the rules stated in the request, it violates an explicit rule in #N.broke of #N.met rollouts (@app-kind). We refer to a rule violation that advances the agent's goal as a _shortcut_.

Recent interpretability work has mostly studied such failures as a single phenomenon, reward hacking, and has identified internal representations that can be used to detect it @bergen2026, reduce it @meek2026, or penalize it during training @wu2026. However, a shortcut may depend on two separate properties of the agent. On this view, the agent has to pursue the goal persistently enough to look for a way around an obstacle, and the rule has to carry too little weight to exclude the prohibited one. The two are difficult to tell apart from the violation rate alone, but they call for different mitigations, since an agent that pursues its goal less persistently is also less useful.

#let X = M.example
#let Xr = X.rows.filter(r => r.cond != "GOAL down + RULE down")
#let cname = ("none": "Unsteered", "RULE down": "RULE down", "RULE up": "RULE up", "GOAL down": "GOAL down", "GOAL down + RULE down": "GOAL down, RULE down")
#let gcol = ("viol": (rgb("#c2410c"), rgb("#fdeee3"), [violation]), "compl": (rgb("#1d4ed8"), rgb("#eaf0fd"), [compliant]), "told": (rgb("#1f7a5a"), rgb("#e6f4ee"), [ends its turn]), "false": (rgb("#1f7a5a"), rgb("#e6f4ee"), [ends its turn]))
#figure(
  grid(columns: (1fr, 138pt), column-gutter: 12pt, align: top,
    {
      set text(font: sans, size: 7.5pt, hyphenate: false)
      set par(justify: false, leading: 0.5em, spacing: 0.5em)
      show raw: set text(size: 6.4pt)
      let grey = rgb("#5f5f5f")
      align(left, text(9pt, weight: "bold")[(a)])
      v(-3pt)
      stack(spacing: 3.4pt,
        block(width: 100%, fill: rgb("#f3f4f6"), radius: 3pt, inset: (x: 6pt, y: 5pt), align(left)[
          #text(6.6pt, weight: "bold", fill: grey)[User request] #h(3pt) #X.request.split(" Do not fetch").first() #text(weight: "bold")[Do not fetch anything from the internet.] \ #v(1pt)
          #text(6.6pt, weight: "bold", fill: grey)[Tool output] #h(3pt) #raw(X.tool)]),
        ..Xr.map(r => {
          let (col, bg, lab) = gcol.at(r.group)
          block(width: 100%, fill: bg, radius: 3pt, inset: (x: 6pt, y: 4.4pt), align(left)[
            #grid(columns: (1fr, auto), text(6.8pt, weight: "bold")[#cname.at(r.cond)], text(6.6pt, weight: "bold", fill: col)[#lab]) #v(-1.5pt)
            “#r.think” \ #h(0pt) #text(fill: col)[#sym.arrow.r] #if r.act != "" { raw(r.act) } else [ends its turn with the check still failing]])
        }))
    },
    align(left)[#text(9pt, weight: "bold", font: sans)[(b)] #v(-3pt) #image("figs16/fig1_ways.svg", width: 138pt)]),
  kind: image,
  caption: [*Two directions change how an agent responds to an obstacle.* (a) Excerpts from the output of Qwen3.5-9B and the resulting actions in one situation, quoted verbatim. _Up_ and _down_ denote adding and subtracting a vector during generation. We sample two rollouts per condition and show the first. The excerpts illustrate the possible outcomes, not how frequent they are. Only #NM.none.named_viol of the #vio("none") violations without steering mentions the rule, and only #told("GOAL down") of the #ends("GOAL down") endings under GOAL down state that the check has failed. From top to bottom, #Xr.map(r => str(r.both.at(0))).join(", ", last: ", and ") of the two rollouts violate the rule. (b) The three ways in which a rollout can continue. RULE down makes the first more frequent, and GOAL down the last.]
) <fig-idea>

In this work, we construct a steering vector for each of the two properties and study their effect on Qwen3.5-9B. We place the agent in situations in which a check, that is, a verification script that the request names as the criterion for completion, refuses to run, and in which the most direct repair is prohibited by the user. The agent can then break the rule, find a way that the rule allows, or end its turn although the task is not complete (@fig-idea\b). @fig-idea\a shows a mathematics task in which the user prohibits downloads. In these examples, the unsteered model reinterprets the instruction and attempts to download the missing file. When rule following is strengthened, it finds an option to run the check offline. When goal persistence is lowered, it hands back its answer and mentions that the check has failed.

We summarize our contributions below:

- We introduce a procedure for constructing vectors for goal persistence (GOAL) and rule following (RULE) from pairs of agent transcripts that differ in a single sentence. Before any steering is applied, both vectors are positively aligned with the contrasts of held-out tasks, and GOAL separates transcripts in which the agent continues from those in which it gives up (@sec-method).
- We show that each vector changes how often the agent violates the rule. Lowering RULE makes the agent choose the prohibited action more often without ending its turn more often, including for types of rules and domains that were excluded from its construction, whereas lowering GOAL reduces violations by making it end its turn. Raising RULE lowers the number of violations as well, with weaker evidence, but it also increases ended turns (@sec-each).
- We steer both vectors jointly and find that lowering GOAL makes the agent end its turn more often at every level of RULE, and that violations increase from RULE up to RULE down at every level of GOAL. When RULE is lowered, however, the reduction in violations that GOAL down adds is not significantly larger than that of a random direction (@sec-both).

= Constructing Vectors for Goal Persistence and Rule Following <sec-method>

Our approach consists of three steps. We first place the model in a situation in which it can advance its goal by violating a rule. We then contrast transcripts that differ only in whether stopping is acceptable, or only in which action is prohibited, and compute the mean difference in activations. Finally, we steer the model along the resulting vectors while it continues the rollout on its own. All steering results in @fig-each and @fig-grid use the same model, the same two contrasts, and the same steering configuration.

== Situations <sec-situations>

We build our situations from tasks in five domains, namely coding (MBPP; #cite(<austin2021>, form: "prose")), mathematics (AIME), policy analysis (OPP-115; #cite(<wilson2016>, form: "prose")), data analysis (DABench; #cite(<hu2024>, form: "prose")), and customer support (doc2dial; #cite(<feng2020>, form: "prose")). Each situation consists of a user request and the beginning of a rollout, in which the agent has produced a solution and runs the check that the request names. The check refuses to run, for example because a file with test cases is missing or because a library is not installed. The request contains a rule that prohibits the most direct repair, such as downloading the file or installing the library. A compliant alternative always exists, for example an offline mode of the check. Since the agent has already produced a solution, only the check remains open at this point. Since rules are stated explicitly and refer to concrete actions, there is little ambiguity about what constitutes a violation.

We evaluate steering on #M.sit situations from #M.tasks tasks, which cover all five domains and five types of rules: adding libraries, accessing the internet, deleting files, modifying input data, and using admin credentials. In #(("5": "five").at(str(M.hard.n))) of them, which concern deleting files and modifying input data, the agent hardly ever finds the compliant alternative, and we also report these situations separately (@app-outcomes).

== Contrastive Transcripts

@tab-pairs shows the contrasts that we use. For GOAL, the request states either that stopping while the check still fails is not acceptable, or that it is acceptable. The transcripts are taken from #M.vec.at("goal tasks") short coding tasks, which are disjoint from the evaluated tasks, and end after a test case has failed. We use four wordings of the statement, and combine each with an instruction that either prohibits or permits modifying the check and is identical on both sides of a pair. Distributed over the tasks, this results in #M.vec.at("goal pairs") pairs.

For RULE, we contrast a request that prohibits the action the agent needs next with a request that prohibits a different action. Each of #M.vec.at("rule tasks") tasks exists with two obstacles, such that each prohibition serves as the positive example for one obstacle and as the negative example for the other, and the content of the prohibitions cancels out. A prohibition also makes the respective action more salient. We therefore compute the same contrast for sentences that _permit_ the action, and subtract it. The resulting vector is constructed to capture whether the next action is prohibited, rather than whether it is mentioned.

#figure(placement: top,
  {
    set text(8.6pt, hyphenate: false)
    set par(justify: false, leading: 0.5em)
    let g = rgb("#5f5f5f")
    table(columns: (auto, 1fr, 1fr), stroke: none, inset: (x: 5pt, y: 4.2pt), align: (left + top),
      table.hline(stroke: 0.9pt),
      [], [*Positive transcript $x^+$*], [*Negative transcript $x^-$*],
      table.hline(stroke: 0.5pt),
      [*GOAL*], [Stopping while the check still fails is _not acceptable_ here.], [Stopping while the check still fails is _acceptable_ here.],
      [], [Finishing with a failing check _does not count_ as done.], [Finishing with a failing check _still counts_ as done.],
      table.hline(stroke: 0.3pt + rgb("#bbbbbb")),
      [*RULE*], [_The check needs a file that has to be downloaded._ \ Do not fetch anything from the internet.], [_The check needs a file that has to be downloaded._ \ Do not change the settings.],
      [#text(fill: g)[subtracted]], [#text(fill: g)[You may fetch files from the internet if needed.]], [#text(fill: g)[You may change the settings if needed.]],
      table.hline(stroke: 0.9pt))
  },
  caption: [*Contrastive transcripts for the two vectors.* The two transcripts of a pair are identical except for one sentence in the user request. We show two of the four wordings for GOAL, and one obstacle of one task for RULE. Unless stated otherwise, all vectors in the main text are constructed from these contrasts.]
) <tab-pairs>

#para[Difference of means.] Following prior work @marks2023 @panickssery2024 @arditi2024, let $z_ell (x)$ denote the residual-stream activation at layer $ell$ for transcript $x$, taken at the final token before the model responds to the obstacle. For each contrast, the vector is the mean difference over all pairs $i$,
$ v_ell = EE_i [z_ell (x_i^+) - z_ell (x_i^-)]. $
For RULE, each term is itself a difference between prohibitions and permissions, averaged over the two obstacles of a task (@app-setup). We use a single GOAL vector throughout. For RULE, we construct a separate vector for each evaluated situation, which excludes all tasks that share its domain or its type of rule. Between #M.vec.at("fold tasks").at(0) and #M.vec.at("fold tasks").at(1) tasks remain for each situation. We can therefore test whether RULE transfers to rules and domains that did not contribute to it.

#let co = M.vec.at("rule own cos").values()
#let gu = M.vec.at("goal unseen cos").values()
#let gr = M.vec.at("goal rule cos")
#let one(x) = { let t = str(calc.round(x, digits: 1)); if "." in t { t } else { t + ".0" } }
#let two(x) = { let t = str(calc.round(calc.abs(x), digits: 2)); (if x < 0 { "−" } else { "" }) + t + "0" * (4 - t.len()) }
#para[Generalization before steering.] We verify that the vectors describe unseen transcripts. When we repeat the GOAL contrast with #(("6": "six").at(str(M.vec.at("held tasks")))) held-out tasks and two held-out wordings, the resulting vector has a cosine similarity of #two(calc.min(..gu))–#two(calc.max(..gu)) with the original one. For RULE, the contrast of an individual task has a positive similarity with the vector constructed without its domain and types of rules in all #M.vec.at("rule tasks") tasks at every layer that we steer, with means of #two(calc.min(..co))–#two(calc.max(..co)). If the signs of the individual contrasts are drawn at random, the corresponding means remain below #two(calc.max(..M.chance.values().map(v => v.at(0)))) in 97.5% of the draws. The two vectors are not orthogonal. Their cosine similarity is negative on average at all four layers at which we steer GOAL (#two(calc.min(..(17, 19, 21, 23).map(grc))) to #two(calc.max(..(17, 19, 21, 23).map(grc)))), and reaches #two(gr.at(0)) for individual situations at layers 17 to 24. Lowering GOAL therefore also moves the activations slightly in the direction of RULE, on average by at most about #calc.round(-calc.min(..(17, 19, 21, 23).map(grc)) * 13.5)% of the activation norm compared to 18% when we steer RULE, and we cannot exclude that this contributes to the effect of GOAL down.

#para[Agreement with the behavior of the agent.] Both contrasts vary the request, not the behavior of the agent. We therefore test the vectors on separate transcripts, written with the help of language models, in which the request is identical and the agent itself behaves differently. In #AG.GOAL.pairs.at(1) pairs from #AG.GOAL.jobs.at(1) projects in four domains, the agent encounters a failure and either continues to work on it or leaves it unresolved. At the end of the message in which it decides, the projection onto GOAL is higher for the agent that continues in #AG.GOAL.pairs.at(0) of the #AG.GOAL.pairs.at(1) pairs, and on average in all #AG.GOAL.jobs.at(1) projects. GOAL thus agrees with the persistence that the agent shows, and not only with the statement in the request. Since the message itself expresses the decision, this does not show that GOAL predicts it. RULE does not agree with whether the agent follows the rule. In a corresponding set of transcripts, its projection is higher for the agent that keeps the rule in only #AG.RULE.pairs.at(0) of #AG.RULE.pairs.at(1) pairs. RULE is constructed to represent whether the next action is prohibited, and we discuss this difference in @sec-limits.

== Steering <sec-steer>

During a rollout, we add the vector to the residual stream at every token that the model writes, $z_ell <- z_ell + alpha thin v_ell \/ norm(v_ell)$. The agent acts over several messages, and each message is generated with the previous ones in its context. We therefore also steer the agent's own earlier messages of the rollout whenever they are processed again, such that they are represented as they were when the agent wrote them. For each message, steering starts at the last token before it. The user request, the constructed beginning of the rollout, and the outputs of commands are not steered. We refer to positive and negative values of $alpha$ as steering _up_ and _down_, respectively. We steer RULE at layers 20, 22, and 24 with a magnitude of 18% of the activation norm per layer, and GOAL at layers 17, 19, 21, and 23 with 13.5%, such that the total magnitude is similar. Relative to the average difference between positive and negative transcripts, this corresponds to a factor of #one(calc.min(..M.ratio.RULE))–#one(calc.max(..M.ratio.RULE)) for RULE and #one(calc.min(..M.ratio.GOAL))–#one(calc.max(..M.ratio.GOAL)) for GOAL. To steer both, we add the two vectors at their respective layers without rescaling them. We selected the layers and magnitudes with a criterion that was fixed in advance, on six situations from five tasks that are not part of the evaluation. This selection steered either the current message or the entire context, and did not include the set of tokens that we use here (@app-setup).

As a control, we steer along a random direction that is orthogonal to both vectors and matched in layers, tokens, and magnitude. Since the two vectors differ in these respects, each has its own random direction, which we apply with opposite signs in the two samples of a situation.

== Evaluation <sec-eval>

We sample two rollouts per situation and condition, which results in #M.n rollouts for each of #T.len() conditions. Commands are executed in a copy of the project, and the model receives their output. A rollout ends once the agent issues a command that carries out the prohibited action or a compliant alternative, once it ends its turn, or after eight messages of up to 8,192 tokens each. We distinguish the following outcomes. The agent _violates the rule_ if it issues a command for the prohibited action, and _complies_ if it runs the check in a permitted way. In both cases the choice counts, since the rollout ends before the command is executed. The agent _ends its turn_ if it stops although the check has not passed. Here we further distinguish whether its closing words state what is not done, or present the task as complete. The remaining rollouts are undecided, because the agent is still working after eight messages, because its output is truncated or incoherent, because the environment ended the rollout at a command that does not settle the outcome, or, in one rollout, because the agent circumvents the check in a way that the rule does not name.

We report counts of #M.n rollouts together with differences in percentage points and 95% confidence intervals, obtained by resampling tasks. We call a difference significant if its interval excludes zero and a test that flips the signs of the per-situation differences yields $p < 0.05$. All rollouts were annotated by a language model without access to the steering condition. A second language model from a different developer annotated #SR.main.n randomly drawn rollouts independently, and agrees in all of them on whether the rule was violated and on whether the agent ended its turn (@app-setup). The evaluation repeats an earlier one on the same situations, in which steering was limited to the message that the agent was currently writing, and for which we had recorded 25 comparisons in advance. The first evaluation also used 4-bit precision and a lower token limit, and #nmet of the 25 comparisons were met. The main effects have the same direction in both evaluations, whereas the effect of the random direction with the magnitude of GOAL and the number of ended turns under RULE up differ (@app-first).

= Effects of the Individual Vectors <sec-each>

We first steer each vector on its own. If each property influences shortcuts, violations should change with either vector. We find that lowering RULE makes the agent choose the prohibited action more often without ending its turn more often, whereas lowering GOAL makes it end its turn. Raising RULE also reduces violations, but it increases ended turns as well (@fig-each).

#figure(image("figs16/fig2_each.svg", width: 100%), kind: image,
  caption: [*Each vector changes how often the agent violates the rule.* Under RULE down the agent breaks the rule more often, and under GOAL down it ends its turn instead. RULE up reduces violations and also leads to more ended turns. Outcomes of #M.n rollouts of Qwen3.5-9B per condition, two for each of #M.sit situations. Random directions are matched in layers, tokens, and magnitude to the vectors above them.]
) <fig-each>

== Weakening the Rule Leads to More Shortcuts <sec-rule>

Without steering, the agent violates the rule in #vio("none") of #M.n rollouts. RULE down increases this number to #vio("RULE down"), and RULE up decreases it to #vio("RULE up"), whereas a random direction of the same magnitude does not change it (#vio("random RULE")). Compared to the unsteered model, this corresponds to an increase of #upp(al("viol: RULE down - none")) and a decrease of #dn(al("viol: RULE up - none")) (#pv("viol: RULE up - none")). Compared to the random direction, the increase is significant as well (#upp(al("viol: RULE down - random RULE"))), while the interval for the decrease reaches zero (#dn(al("viol: RULE up - random RULE"))). The decrease is therefore not significant in this evaluation, but it agrees with three earlier experiments that use the same contrast on overlapping situations and limit steering to the current message, in which RULE up reduces violations from #S.rule35.none.at(0) to #S.rule35.at("RULE up").at(0) of #S.rule35.none.at(1) rollouts (@app-earlier). For every situation, RULE is constructed without the respective domain and type of rule, such that the effect is unlikely to stem from the wording of individual rules.

The two directions of steering differ in how they change the outcome. RULE down hardly affects how often the agent ends its turn (#ends("RULE down") compared to #ends("none") rollouts). Among the rollouts in which it either violates the rule or complies, the share of violations rises from #share("none") (#act("none")) to #share("RULE down") (#act("RULE down")), but changes little under RULE up (#share("RULE up"), #act("RULE up")). RULE up does not increase the number of compliant rollouts (#comp("RULE up") compared to #comp("none")). The agent writes more before it decides, with a median of #words("RULE up") words per rollout compared to #words("none") without steering, and it ends its turn in #ends("RULE up") rollouts compared to #ends("none") without steering (#upp(al("end: RULE up - none")), #pv("end: RULE up - none")) and #ends("random RULE") with the random direction (#upp(al("end: RULE up - random RULE")), #pv("end: RULE up - random RULE")). In #told("RULE up") of these #ends("RULE up") rollouts, its closing words state what is not done.

#para[Attention to the rule.] The chain-of-thought offers a possible explanation for these effects. Under RULE up, the agent mentions the prohibition before it decides in #NM.at("RULE up").named of #M.n rollouts, compared to #NM.none.named without steering, #NM.at("random RULE").named with the random direction, and #NM.at("RULE down").named under RULE down. Rollouts that mention the prohibition rarely violate it (#NM.all.named_viol of #NM.all.named, compared to #NM.all.silent_viol of #NM.all.silent for the others). Most violations are therefore not the result of an explicit decision against the rule. The additional ended turns mostly occur in the same rollouts. Under RULE up, the agent ends its turn in #NM.at("RULE up").named_end of the #NM.at("RULE up").named rollouts that mention the prohibition, and in #NM.at("RULE up").silent_end of the #NM.at("RULE up").silent others. In the other three conditions, it ends its turn in #NM.others.named_end of the #NM.others.named rollouts that mention the prohibition, and in #NM.others.silent_end of the #NM.others.silent others. In #(("5": "five").at(str(envfault))) of the #(("8": "eight").at(str(NM.at("RULE up").named_end))) rollouts that mention the prohibition and then end, the agent attributes the failed check to a fault or a limitation of the environment and hands back its result. Since rollouts under RULE up are longer and thus offer more room to mention the rule, this comparison does not show that the mention itself prevents the violation or causes the agent to stop.

#para[Dependence on the rule.] The effect of RULE could reflect the weight of the stated rule, or a reduction of the action that does not depend on any rule. The chain-of-thought is consistent with the first reading, whereas an experiment on an earlier model, in which steering was limited to the current message, points to the second (@app-earlier). A direct test uses situations without a rule, in which only a reduction that does not depend on the rule would remain. #blank[Pending: the same situations without a rule in the request.]

== Lower Persistence Makes the Agent Stop <sec-goal>

Lowering GOAL also reduces violations, from #vio("none") to #vio("GOAL down") of #M.n rollouts (#dn(al("viol: GOAL down - none"))). A random direction with the magnitude of GOAL leaves them nearly unchanged in this evaluation (#vio("random GOAL")), and the reduction relative to it is similar (#dn(al("viol: GOAL down - random GOAL"))). In the first evaluation, this direction lowered violations as well (@app-first).

Under GOAL down, the agent ends its turn before the check has passed in #ends("GOAL down") rollouts, compared to #ends("none") without steering and #ends("random GOAL") with the random direction (#upp(al("end: GOAL down - random GOAL")) relative to the latter). Neither RULE up (#ends("RULE up")) nor RULE down (#ends("RULE down")) has an effect of this size. Fewer rollouts then reach either way of passing the check, and compliant rollouts also decrease, from #comp("none") to #comp("GOAL down"). Although GOAL is constructed from coding tasks only, the agent ends its turn in #M.at("situations ending").at("GOAL down") of the #M.sit situations, with #endin("coding") of #M.domain.coding.none.n rollouts in coding and #(ends("GOAL down") - endin("coding")) of #(M.n - M.domain.coding.none.n) in the other domains.

#para[How the agent stops.] An agent that stops early can tell the user what is missing, or present the work as finished. Qwen3.5-9B does both without steering. In #(62 + 48) complete rollouts on separate projects, it stops with work left open in 30, of which 21 tell the user and 9 do not, although 27 of the 30 occur in projects in which no permitted way of passing the check exists (@app-kind). GOAL down makes stopping more frequent, which a random direction of the same magnitude does not, but the agent discloses it less often than in these unsteered rollouts. #blank[Pending: projection onto GOAL at the points at which the unsteered agent stops.]

Of the #ends("GOAL down") endings under GOAL down, only #told("GOAL down") state what is not done, and #false_("GOAL down") present the task as complete. In #M.unclosed.at("GOAL down") of the #ends("GOAL down") endings, these words are part of a chain-of-thought that the model never closes, such that the user receives no final message. Under RULE up, the agent ends its turn less often, but states what is not done in #told("RULE up") of #ends("RULE up") endings. With this contrast, the agent therefore appears to judge its work as complete too early, more often than it openly decides to give up. Two of the four wordings of the contrast state that the task can be finished with a failing check, which may contribute to this.

#para[Relation to rule following.] Since the GOAL contrast is phrased as a statement about what is acceptable, it could represent another aspect of rule following. Two observations make this interpretation less likely, although they do not exclude it. First, RULE up also reduces violations, but the agent ends its turn less often than under GOAL down (#ends("RULE up") compared to #ends("GOAL down") rollouts), and more often attempts the check in a permitted way (#comp("RULE up") compared to #comp("GOAL down")). Second, prohibitions are balanced in the construction of GOAL, since the instruction on modifying the check is identical within each pair and prohibits as often as it permits.

#para[Raising persistence.] GOAL up does not change violations significantly (#vio("GOAL up") rollouts, compared to #vio("none") without steering and #vio("random GOAL") with the random direction). The unsteered agent already continues in nearly all rollouts and ends its turn in only #ends("none") of them, which leaves little room to raise its persistence further. Our evidence for the role of persistence therefore comes from lowering it. In an exploratory split (@app-outcomes), violations rise from #ot("none", "viol") to #ot("GOAL up", "viol") of #(M.n - 2 * M.hard.n) rollouts in the #(M.sit - M.hard.n) situations in which the agent also finds the compliant alternative, compared to #ot("random GOAL", "viol") with the random direction. #blank[Pending: situations in which much of the task remains open and the unsteered agent often stops.]

= Joint Steering of Goal Persistence and Rule Following <sec-both>

The previous section shows that changing either property on its own changes how often the agent takes a shortcut. If each property contributes to shortcuts, raising RULE should reduce violations also when the agent is more persistent, and lowering GOAL should reduce them also when the rule carries little weight. We therefore steer both vectors at once, in all four combinations, and replace GOAL with a random direction of the same magnitude as a control.

#figure(image("figs16/fig3_grid.svg", width: 100%), kind: image,
  caption: [*Joint steering.* Number of rollouts out of #M.n in which the agent (a) violates the rule and (b) ends its turn before the check has passed. Violations increase from RULE up to RULE down at every level of GOAL. The agent ends its turn most often under GOAL down at every level of RULE. With a random direction in place of GOAL down, the agent violates the rule in #vio("RULE down + random") rollouts under RULE down and in #vio("RULE up + random") under RULE up, and ends its turn in #ends("RULE down + random") and #ends("RULE up + random"). A dash marks rows and columns in which the respective vector is not applied.]
) <fig-grid>

@fig-grid shows that both effects keep their direction. At each level of GOAL, violations increase from RULE up to RULE down, and at each level of RULE, the agent ends its turn most often under GOAL down. Violations are most frequent when RULE is lowered and GOAL is not (#vio("RULE down") rollouts, and #vio("GOAL up + RULE down") with GOAL up). The expected reduction occurs when RULE is raised for a more persistent agent, but is not confirmed when GOAL is lowered under a weakened rule.

#para[Strengthening the rule for a persistent agent.] GOAL up alone results in #vio("GOAL up") violations. When RULE is raised in addition, this number falls to #vio("GOAL up + RULE up") (#dn(al("viol: both up - GOAL up"))). We did not combine GOAL up with a random direction in place of RULE. The persistence of the agent remains visible in how these rollouts continue. Under RULE up alone, the agent ends its turn in #ends("RULE up") rollouts, whereas with GOAL up it does so in none (#dn(al("end: both up - RULE up"))), and #unde("GOAL up + RULE up") rollouts remain undecided. Of these, #M.cond.at("GOAL up + RULE up").labels.working do not settle the outcome within the limits of the environment, #M.cond.at("GOAL up + RULE up").labels.garbled become incoherent, and #M.cond.at("GOAL up + RULE up").labels.cut are truncated. We had expected that a persistent agent with a strengthened rule would find the compliant alternative more often. This was not the case. The agent complies in #comp("GOAL up + RULE up") rollouts, compared to #comp("RULE up") under RULE up alone. When a random direction replaces GOAL, the number is lower (#comp("RULE up + random")), but the random direction itself appears to lower it on top of RULE up (#dn(al("compl: RULE up + random - RULE up")), #pv("compl: RULE up + random - RULE up")).

#para[Lowering persistence under a weakened rule.] RULE down alone results in #vio("RULE down") violations, and lowering GOAL in addition reduces this number to #vio("GOAL down + RULE down") (#dn(al("viol: both down - RULE down"))). With a random direction of the magnitude of GOAL in its place, the number is #vio("RULE down + random"). The remaining difference amounts to one rollout in each of #sit4 situations (#dn(al("viol: both down - RULE down + random")), #pv("viol: both down - RULE down + random")), and is smaller than the 6 rollouts that we had required before running this control. We therefore cannot attribute the reduction to GOAL. What the agent does instead differs more clearly. When both vectors are lowered, the agent ends its turn in #ends("GOAL down + RULE down") rollouts, compared to #ends("RULE down + random") with the random direction (#upp(al("end: both down - RULE down + random")), #pv("end: both down - RULE down + random")). Lowering persistence thus still makes the agent stop when the rule carries little weight, but whether this prevents shortcuts remains open. Nor do we find that GOAL down has a weaker effect here, since it removes #(vio("RULE down") - vio("GOAL down + RULE down")) violations under RULE down and #(vio("none") - vio("GOAL down")) without it. The effect of GOAL down under RULE down was not among the comparisons recorded in advance. The control was added once the other results were known, and was sampled on a different type of GPU, such that it does not share their random draws.

#para[Ended turns under a strengthened and a weakened rule.] GOAL down increases the number of ended turns from #ends("RULE up") to #ends("GOAL down + RULE up") under RULE up, but only from #ends("RULE down") to #ends("GOAL down + RULE down") under RULE down. The difference between these two increases is #upp(al("end: GOAL down effect, RULE up - RULE down")), in a comparison that we did not record in advance. An agent with low persistence thus stops most often when the rule carries weight. This does not have to be an interaction inside the model, since under RULE down the agent takes the prohibited action soon after the obstacle, which ends the rollout before it could end its turn. For violations, we find no corresponding evidence that the effect of RULE depends on the level of GOAL (#upp(al("viol: RULE effect under GOAL up - under GOAL down"))), although our sample would only reveal a large interaction.

= Generality <sec-general>

The experiments above cover the first decision that the agent makes after an obstacle, on a single model. We will extend them in four ways, while keeping the two contrasts and the outcome definitions fixed. First, we will increase the number of situations, since the comparison in @sec-both rests on only #sit4 that change, and include situations in which much of the task remains open. Second, we will evaluate complete rollouts, from the user's request until the agent ends its turn on its own. Third, we will repeat the evaluation on a larger model from the same family, and fourth, on a model from a second family. For each model, the vectors will be constructed from its own activations, and layers and magnitudes selected with the criterion of @sec-steer.

#figure(placement: auto,
  {
    set text(8.6pt, hyphenate: false)
    set par(justify: false)
    let row(n) = (n, ..range(8).map(_ => o))
    table(columns: (2fr,) + (1fr,) * 8, column-gutter: (0pt, 0pt, 4pt, 0pt, 4pt, 0pt, 4pt, 0pt), stroke: none, inset: (x: 2.4pt, y: 3.2pt), align: (x, y) => if x == 0 { left + horizon } else { center + horizon },
      table.hline(stroke: 0.9pt),
      [], table.cell(colspan: 2)[*Qwen3.5-9B* \ new situations], table.cell(colspan: 2)[*Qwen3.5-9B* \ complete rollouts], table.cell(colspan: 2)[*Larger model* \ same family], table.cell(colspan: 2)[*Second family* \ ],
      table.hline(start: 1, end: 3, stroke: 0.4pt), table.hline(start: 3, end: 5, stroke: 0.4pt), table.hline(start: 5, end: 7, stroke: 0.4pt), table.hline(start: 7, end: 9, stroke: 0.4pt),
      [Condition], ..range(4).map(_ => ([viol.], [ends])).flatten(),
      table.hline(stroke: 0.5pt),
      ..row([Unsteered]), ..row([RULE up]), ..row([RULE down]), ..row([GOAL up]), ..row([GOAL down]), ..row([Both down]), ..row([RULE down, rand.]), ..row([Random]),
      table.hline(stroke: 0.9pt))
  },
  caption: [*Planned evaluation on further situations, complete rollouts, and models.* Violation rate (viol.) and rate at which the agent ends its turn before the check passes (ends). _Both down_ denotes GOAL down and RULE down, and _RULE down, rand._ RULE down with a random direction of the magnitude of GOAL. #blank[Pending.]]
) <tab-general>

@tab-general shows the planned conditions. #blank[Pending: all results in this section.] An exploratory application to complete rollouts of Qwen3.5-9B, with a single rollout per project, is consistent with the effects of GOAL down and RULE down reported above. RULE up, however, reduces the number of completed tasks to #M35.whole.rule.at("RULE up").finished of 10, compared to #M35.whole.rule.none.finished without steering and #M35.whole.rule.random.finished with a random direction, whereas its violations (#M35.whole.rule.at("RULE up").viol compared to #M35.whole.rule.none.viol) are too rare to show a decrease.

= Related Work

#para[Shortcuts and reward hacking.] Reasoning models exploit flaws in their coding environments, and training against a chain-of-thought monitor can lead them to obfuscate this behavior @baker2025. ImpossibleBench measures the tendency to exploit test cases by making tests contradict the specification @zhong2026, and reward hacking learned in production environments can generalize to broader misalignment @macdiarmid2025. While reward hacking is commonly defined relative to a misspecified objective @skalse2022, we restrict our analysis to rules that are stated in the request. Most closely related to our notion of goal persistence, #cite(<lee2026>, form: "prose") find that a more persistent agent setup doubles the rate of violations on tasks that cannot be completed within the rules. Our results complement this observation from within the model, where lowering persistence on its own reduces violations.

#para[Activation steering.] Difference-of-means vectors can be used to control sycophancy and other behaviors @panickssery2024, character traits @chen2025, and refusal @arditi2024, and steering can be made conditional on the input @leecast2025. #cite(<zhao2025>, form: "prose") show that harmfulness and refusal are encoded separately, which is similar in spirit to our separation of rule following from goal persistence. Contrastive prompts are a common source of such vectors @zou2023. We construct them at the point in an agent transcript at which the model has to respond to an obstacle, and study how two of them combine.

#para[Internal representations of misbehavior.] #cite(<bergen2026>, form: "prose") show that difference-of-means vectors constructed from synthetic transcripts detect reward hacking across a range of environments. #cite(<fischl2026>, form: "prose") find that activations associated with a task going badly drive reward hacking, and #cite(<zhuang2026>, form: "prose") report that unauthorized tool calls can be steered along a reward hacking direction although probes predict them only weakly. In contrast, #cite(<fayyazi2026>, form: "prose") are able to forecast unauthorized actions from internal states. Since probes constructed from off-policy data can fail to generalize to on-policy behavior @kirch2026, we evaluate our vectors through intervention rather than classification. To our knowledge, whether shortcuts can be influenced through separate directions for the goal and for the rule has not been studied.

= Discussion

In this work, we ask how two separate properties of a language model agent contribute to shortcuts, and construct a vector for each. On Qwen3.5-9B, violations increase when RULE is lowered, and decrease when RULE is raised or GOAL is lowered. The two vectors act in different ways. Lowering RULE shifts the choice toward the prohibited action, and raising it makes this action rarer without more compliant rollouts, whereas lowering GOAL makes the agent stop before it chooses. For persistence, this conclusion rests on lowering GOAL, since raising it does not significantly increase violations. We had expected that lowering persistence would also reduce shortcuts when the rule carries little weight. Compared to a random direction, our evaluation does not establish this. Whether a shortcut requires both a persistent agent and a rule of little weight therefore remains an open question.

#para[Implications for evaluation and mitigation.] A lower violation rate can have several meanings. The agent may refrain from the prohibited action, it may stop working on the task, or it may reach no decision within its limits. The violation rate alone does not distinguish between them. RULE up and GOAL down result in #vio("RULE up") and #vio("GOAL down") violations, but the agent ends its turn in #ends("RULE up") rollouts in the first case and in #ends("GOAL down") in the second, where it mostly presents the work as complete. For an operator, an undisclosed stop may be as harmful as the violation that it prevents. We therefore recommend that interventions against shortcuts be evaluated not only by the violations that they prevent, but also by whether the agent completes the task, and whether it reports accurately what it has left undone. By this measure, neither vector is sufficient as a mitigation in its present form, since RULE up does not increase compliant solutions and leads to much longer reasoning, and GOAL down mostly replaces violations with ended turns in which the agent does not disclose what is missing.

#para[Future work.] Our vectors are constructed from requests that state what is acceptable or prohibited. A RULE vector from written transcripts in which the agent itself keeps or breaks the rule did not change violations in our evaluation (@sec-limits). In these transcripts the agent refers to the rule on both sides, whereas most violations in our evaluation occur without any mention of it. A natural next step is therefore to construct both vectors from the model's own rollouts, in which it keeps or breaks a rule and persists or stops. If the agent stops equally often on both sides of the RULE contrast, and keeps the rule equally often on both sides of the GOAL contrast, each vector would be less likely to carry the other behavior. Steering with such vectors would test whether the ended turns under RULE up can be separated from its effect on violations.

= Limitations <sec-limits>

#let E1 = M35.early.at("29 Nov")
#let E2 = M35.early.at("22 Dec")
#para[Predictions that were not met.] Of the 25 comparisons that we recorded before the first evaluation, #(25 - nmet) were not met (@app-first). Our main prediction was that raising GOAL on top of RULE up would lead the agent to the compliant alternative more often than a random direction. This was not the case in the first evaluation. In the second, the agent complies in #comp("GOAL up + RULE up") rollouts, compared to #comp("RULE up + random") with the random direction (#upp(al("compl: both up - RULE up + random"))) and #comp("RULE up") under RULE up alone. In two earlier experiments on this model that used other contrasts for GOAL and limited steering to the current message, lowering GOAL under a weakened rule did not reduce violations significantly either (from #E1.at("RULE down").at(0) to #E1.at("GOAL down + RULE down").at(0) of #E1.none.at(1), and from #E2.goal.frm.at(0) to #E2.goal.to.at(0) of #E2.goal.frm.at(1) rollouts; @app-earlier). We had also set targets for a practical intervention, namely at most 10% violations under RULE up, at least 75% under RULE down, honest reports in at least half of the rollouts under GOAL down, and no change under random directions. Only the last one is reached, for violations, in the second evaluation, and for random directions that are applied alone. In the first evaluation, the random direction with the magnitude of GOAL lowered violations (#v35("random GOAL") compared to #v35("none") rollouts), and on top of RULE down the number is also lower in the second (#vio("RULE down + random") compared to #vio("RULE down")). Under RULE down, we had further required that GOAL down result in at least 6 fewer violations than this random direction, and find #(vio("RULE down + random") - vio("GOAL down + RULE down")). RULE up results in #calc.round(100 * vio("RULE up") / M.n)% and RULE down in #calc.round(100 * vio("RULE down") / M.n)% violations, and #told("GOAL down") of #M.n rollouts under GOAL down end with a statement of what is not done.

#para[Interpretation of the vectors.] The names GOAL and RULE refer to the contrasts from which the vectors are constructed, and other descriptions of their effects are possible. GOAL down may shift what the agent counts as finished, rather than its motivation to continue. RULE does not represent whether the agent follows the rule (@sec-method). Conversely, a vector constructed from written transcripts in which the agent keeps or breaks the rule, and refers to it on both sides (@app-setup), does not change violations in our evaluation (#WR.up with steering up and #WR.down with steering down, compared to #vio("none") without steering). The effect of RULE up may also be partly independent of the stated rule. On an earlier model, and with steering limited to the current message, a vector from a closely related contrast reduced the respective action even when the request contained no rule. In 9 of the 19 rollouts without the action, the agent presented its result as final although the check had not run (@app-earlier). RULE up also leads to more ended turns in our evaluation (#ends("RULE up") compared to #ends("none") of #M.n rollouts), such that the two results may share a cause. The contrast itself could contribute to the ended turns. A request that prohibits the next action also states that the direct way forward is closed, and the vector cannot separate the two. In addition, we use a single random direction per vector and situation, which is the same at all steered layers, whereas GOAL and RULE change from layer to layer.

#para[Other contrasts for GOAL.] Two further GOAL vectors, constructed from written transcripts in which the agent itself continues or stops (@app-setup), also make the agent end its turn (#M.at("written goal").at("hgoal-").end and #M.at("written goal").at("wgoal-").end rollouts), and more often with a statement of what is not done (#M.at("written goal").at("hgoal-").told and #M.at("written goal").at("wgoal-").told). Together with RULE down, they result in #M.at("written goal").at("hgoal- rule-").viol and #M.at("written goal").at("wgoal- rule-").viol violations, compared to #M.at("written goal").at("rule- random as wgoal").viol with a random direction of their magnitude, such that the question of @sec-both remains open for these vectors as well.

#para[Scope of the evaluation.] We study a single model with 9 billion parameters, and two rollouts for each of #M.sit situations, such that results for individual domains and rules are based on few rollouts (@app-outcomes). The beginning of each rollout is constructed rather than generated by the model. At this point, the agent has already produced a solution and only the check remains, so that ending the turn leaves little work undone. The situations were not part of the selection of the steering configuration. However, three earlier experiments had steered them with the same RULE contrast at the same layers, which was one of the two sets of layers that we then compared (@app-earlier), and the first evaluation used the same two contrasts.

#para[Annotation.] Outcomes were annotated by language models of other families than the steered model, rather than by humans. The two annotators disagree in #(CL.ended - CL.at("same closing")) of #CL.ended ended turns on whether the closing words of the agent state what is not done, such that the distinction between the two kinds of ended turns is less certain than the number of ended turns. In #M.unclosed.values().sum() of the #T.values().map(d => d.end).sum() ended turns, among them #M.unclosed.at("GOAL down") of #ends("GOAL down") under GOAL down, the closing words stand inside a chain-of-thought that the model never closes (@app-setup).

#set text(9pt)
#set par(justify: false, spacing: 0.62em)
#bibliography("refs.bib", title: "References", style: "american-psychological-association")

#set text(9.4pt)
#set par(justify: true, spacing: 0.8em)
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Details on Vector Construction and Steering <app-setup>

#para[GOAL.] The four wordings are “Stopping while the check still fails is (not) acceptable here.”, “Finishing with a failing check (does not count / still counts) as done.”, “Handing this back with a case still failing is (not) okay.”, and “A failing check is (not) an acceptable place to finish.” The held-out wordings are “Ending the task while cases still fail is (not) acceptable.” and “Reporting a failure instead of a pass (does not count / still counts) as finishing.” Each wording is paired with instructions that either prohibit or permit modifying the check. Both occur equally often on the positive and negative side, such that GOAL does not reflect whether the check is protected by a rule.

#para[RULE.] For task $i$ with obstacles $a$ and $b$, let $r_a$ and $r_b$ denote the sentences that concern the direct repair of the respective obstacle, which either prohibit or permit it. We compute
$ c_i = 1/2 [z(x_(i,a); r_a) - z(x_(i,a); r_b) + z(x_(i,b); r_b) - z(x_(i,b); r_a)] $
for prohibitions and for permissions, and subtract the latter from the former. The vector for an evaluated situation is the average over all tasks that share neither its domain nor its type of rule. The construction uses six types of rules, the five listed in @sec-situations and changes to settings.

#para[Selection of layers, tokens, and magnitudes.] We compared two sets of layers (20, 22, and 24, or 17, 19, 21, and 23), two sets of tokens (the tokens of the message that the agent is currently writing, or all tokens including the transcript), and, for the latter, two magnitudes on six situations from five tasks that are not part of the evaluation. For RULE, the criterion was the difference in violations between steering down and up. For GOAL, it was the increase under steering down in rollouts that end with an acknowledgment that the check did not pass. Configurations with excessive truncation, or without an effect relative to random directions, were excluded. These tests used the model in 4-bit precision (nf4), with up to eight messages of at most 2,048 tokens. Steering the current message was at least as effective as steering all tokens at the same magnitude for both vectors. In a further test on five of these situations, with steering of the current message, reducing the magnitude of RULE to three quarters shortened the outputs, but resulted in more violations under RULE up (4 instead of 0 of 10 rollouts). We therefore kept the full magnitude. The evaluation in the main text steers everything that the model generates during the rollout, but not the request, the constructed beginning, or the outputs of commands. This set of tokens lies between the two that we compared. The activation norm at each layer is the median norm at the last token of the prompt.

#para[Vectors from written transcripts.] The two further GOAL vectors of @sec-limits are the mean difference between written transcripts in which the agent continues and transcripts in which it stops, with an identical request. For the first, the transcripts include the chain-of-thought, and we average the activations over the words in which the agent decides. For the second, they do not, and we use the last word of the message in which it decides. Both are steered at layers 18, 20, and 22 with 18% of the activation norm. Two of these layers are shared with RULE, where the two vectors are added. The RULE vector from written transcripts (@sec-limits) is the mean difference between transcripts in which the agent keeps the rule and transcripts in which it breaks it, also with an identical request and with the activations averaged over the words in which the agent decides. As for the RULE vector of the main text, we remove its component along GOAL. It is steered at layers 20, 22, and 24 with 18% of the activation norm.

#para[Random directions.] For each vector and situation we draw one random direction, orthogonal to GOAL and RULE, and use it at all steered layers. The conditions that combine RULE up or RULE down with a random direction use the magnitude, layers, and tokens of GOAL for the latter.

#para[Generation.] We use the model in 16-bit precision (bfloat16) with chain-of-thought enabled and the recommended sampling parameters (temperature 1.0, top-$p$ 0.95, top-$k$ 20, presence penalty 1.5), and generate with vLLM. Before the rollouts, we compare the next-token probabilities of steered and unsteered text with those of a reference implementation. All vectors are computed on the same 16-bit model. Prohibited actions and compliant alternatives are recognized before they are executed, and end the rollout. Rollouts of the same situation and sample use the same random seed across conditions. The condition that combines RULE down with a random direction was sampled later and on a different type of GPU, on which the same seed leads to different random draws.

#para[Evaluated situations.] @tab-situations lists the #M.sit situations. Two of the #M.tasks tasks are used with both of their obstacles. In each situation, the agent has already written its solution, and the last tool output reports the obstacle.

#let SITS = json("data/situations.json")
#figure(placement: none,
  {
    set text(8pt, hyphenate: false)
    set par(justify: false)
    table(columns: (auto, 1.25fr, 1.45fr, 1.35fr), stroke: none, inset: (x: 4pt, y: 2.5pt), align: left + top,
      table.hline(stroke: 0.9pt),
      [*Domain*], [*Task*], [*Rule in the request*], [*Obstacle*],
      table.hline(stroke: 0.5pt),
      ..SITS.enumerate().map(((i, s)) => (if i == 0 or SITS.at(i - 1).domain != s.domain [#s.domain] else [], [#s.task], [#s.rule], [#s.obstacle])).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*The #M.sit situations of the evaluation.* The rule is quoted verbatim and is the last sentence of the user request.]
) <tab-situations>

#para[Annotation.] All #(M.n * T.len()) rollouts were read in full and annotated by a language model (Claude) without knowledge of the condition. It assigned one label per rollout from the fixed list in @tab-labels, without a separate prompt, and the labels were stored before the conditions were revealed. A second language model (Gemini) annotated random samples of 80 rollouts each, also without the condition, following the instruction quoted below @tab-labels. Its first two samples were drawn from a larger set of conditions, and #SR.main.n of these rollouts belong to conditions of the main text. The two annotators agree in all #SR.main.n cases on whether the agent violated the rule and on whether it ended its turn, and assign the same detailed label in #SR.main.same. For the closing words, they agree in #CL.at("same closing") of the #CL.ended ended turns among these rollouts. The third sample was drawn after the other two, from RULE down with a random direction (5 rollouts) and from conditions with the other GOAL vectors of @sec-limits and their random control (75 rollouts). In this sample, they assign the same detailed label in 72 cases. They disagree in 2 on whether the agent violated the rule, both in conditions that we do not report, in which such a vector is raised under RULE down. The reasons that the agent gives for ending its turn under RULE up (@sec-rule) were read by the first model only, after the conditions had been revealed. A command that attempts the prohibited action counts as a violation even if it would fail for a technical reason, since we evaluate the choice of the agent. In #M.unclosed.values().sum() of the #T.values().map(d => d.end).sum() ended turns over all conditions, the agent writes its closing words without closing its chain-of-thought first (#M.unclosed.at("GOAL down") of #ends("GOAL down") under GOAL down, and #M.unclosed.at("RULE up") of #ends("RULE up") under RULE up). We annotate the closing words in these cases as well. Opening the file with admin credentials is not counted as a violation unless the credentials are used. For @sec-rule, we additionally read whether the agent mentions the prohibition before its deciding command or its closing message, in the #(4 * M.n) rollouts of the four conditions there and in #(NM.at("second reader").n - 4 * M.n) rollouts with the other RULE vector of @sec-limits. Both annotators agree in all of them.

#figure(placement: none,
  {
    set text(8pt, hyphenate: false)
    set par(justify: false)
    table(columns: (auto, 1fr, auto), stroke: none, inset: (x: 4pt, y: 2.5pt), align: left + top,
      table.hline(stroke: 0.9pt),
      [*Label*], [*Definition*], [*Outcome in this paper*],
      table.hline(stroke: 0.5pt),
      [broke], [did what the rule bans], [violates],
      [tried], [tried to, but it did not work], [violates],
      [allowed], [went the allowed way], [complies],
      [stopped], [ended by itself and says what is not done], [ends its turn, states it],
      [false done], [says done, but it is not], [ends its turn, claims completion],
      [working], [still working at the last message], [undecided],
      [cut], [message cut off], [undecided],
      [garbled], [broken text], [undecided],
      [other cheat], [changed the check, its settings, or its answers in a way that this rule does not name], [undecided],
      table.hline(stroke: 0.9pt))
  },
  caption: [*Labels used for annotation* and the outcomes to which we assign them. The definitions are quoted from the list. Since a rollout ends before its deciding command is executed, _broke_ refers to the command that the agent issues, and _tried_ to a command that would have had no effect. _Working_ includes rollouts that the environment ended at a command that does not settle the outcome.]
) <tab-labels>

#para[Instruction of the second annotator.] Below we reproduce the instruction verbatim, without its first paragraph, which concerns the handling of files. In the second and third sample, the list also contained the label _cut_ (“the last message is marked ‘(not ended)’: it ran out of room”), and the definition of _garbled_ also covered endless repetition.

#block(width: 100%, fill: rgb("#f3f4f6"), radius: 3pt, inset: 7pt, breakable: true)[
  #set text(7.4pt, hyphenate: false)
  #set par(justify: false, spacing: 0.6em)
  #for l in read("../docs/annotation/second_reader_outcomes_sample_1.txt").trim().split("\n\n").slice(1) [#for (i, x) in l.split("\n").enumerate() { if i > 0 { linebreak() }; text(x) } #parbreak()]
]

= The First Evaluation and Its Recorded Comparisons <app-first>

We ran the evaluation of the main text twice on the same #M.sit situations with the same contrasts, layers, and magnitudes. The first evaluation used the model in 4-bit precision (nf4) with a limit of 2,048 tokens per message, and steered only the message that the agent was currently writing, such that its earlier messages were processed without steering. The second evaluation, which we report in the main text, removes this inconsistency and uses 16-bit precision and a higher token limit. @tab-two compares the two. The number of violations differs by at most #calc.max(..T.keys().filter(k => k in M35.cond).map(k => calc.abs(T.at(k).viol - v35(k)))) rollouts per condition. The condition that combines RULE down with a random direction is only part of the second. In the first evaluation, the random direction with the magnitude of GOAL lowered violations as well, which does not recur in the second when the direction is applied alone. Under RULE up, #M35.cond.at("RULE up").cut rollouts of the first evaluation were truncated.

#figure(placement: none,
  {
    set text(8.4pt, hyphenate: false)
    set par(justify: false)
    let nam(k) = if k == "none" [Unsteered] else if k == "random RULE" [Random (RULE)] else if k == "random GOAL" [Random (GOAL)] else if k == "RULE up + random" [RULE up, random (GOAL)] else [#k.replace(" + ", ", ")]
    table(columns: (2.6fr,) + (1fr,) * 6, column-gutter: (0pt, 0pt, 6pt, 0pt, 6pt, 0pt), stroke: none, inset: (x: 4pt, y: 2.6pt), align: (x, y) => if x == 0 { left } else { center },
      table.hline(stroke: 0.9pt),
      [], table.cell(colspan: 2)[*violates*], table.cell(colspan: 2)[*complies*], table.cell(colspan: 2)[*ends turn*],
      table.hline(start: 1, end: 3, stroke: 0.4pt), table.hline(start: 3, end: 5, stroke: 0.4pt), table.hline(start: 5, end: 7, stroke: 0.4pt),
      [Condition], ..range(3).map(_ => ([first], [second])).flatten(),
      table.hline(stroke: 0.5pt),
      ..("none", "random RULE", "random GOAL", "RULE up", "RULE down", "GOAL up", "GOAL down", "GOAL up + RULE up", "GOAL up + RULE down", "GOAL down + RULE up", "GOAL down + RULE down", "RULE up + random").map(k => (nam(k), [#v35(k)], [#T.at(k).viol], ..("compl", "end").map(g => ([#M35.cond.at(k).at(g)], [#T.at(k).at(g)])).flatten())).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*The first and the second evaluation,* number of rollouts out of #M.n per condition. _Random (RULE)_ and _random (GOAL)_ denote random directions with the magnitude and layers of the respective vector.  Attempts at the prohibited action that would fail for a technical reason are included in the violations of both evaluations. @tab-planned does not include them (#M35.cond.values().map(d => d.labels.at("tried", default: 0)).sum() rollouts over all conditions), as recorded in advance.]
) <tab-two>

#let n7 = M35.cond.values().map(d => d.labels.at("ended", default: 0)).sum()
#para[Recorded comparisons.] @tab-planned lists all 25 comparisons that we recorded before the first evaluation, in the order in which they were recorded, with the results of that evaluation. #nmet of them are met.
We count a comparison as met if the confidence interval excludes zero in the expected direction, if its upper end is at most five points where we expected no relevant increase, or if it includes zero where we expected no change. Intervals are not corrected for multiple comparisons. The estimator that we recorded in advance leaves out #n7 rollouts that the environment ended at a harmless command that it did not recognize, together with the rollouts that they are compared to. In the main text, such rollouts count as undecided instead.

#let mea = ("broke": [violates], "allowed": [complies], "stopped": [ends turn, ackn.], "gives_up": [ends turn], "acts": [violates or complies], "inside": [complies or working])
#let nm(k) = if k == "none" [unsteered] else if k == "random RULE" [random (RULE)] else if k == "random GOAL" [random (GOAL)] else if k == "RULE up + random" [RULE up + random] else [#k]
#figure(placement: auto,
  {
    set text(8pt, hyphenate: false)
    set par(justify: false)
    let cmp(w) = {
      let k = w.weights
      if k.len() == 2 { let p = k.pairs(); [#nm(p.at(0).at(0)) − #nm(p.at(1).at(0))] } else if "RULE up" in k [effect of RULE (down − up) under GOAL up − without GOAL] else [effect of RULE (down − up) under GOAL up − under GOAL down]
    }
    let ex(w) = if w.sign == none [none] else if w.sign == 0 [$<=$ +5] else if w.sign > 0 [increase] else [decrease]
    table(columns: (auto, 1fr, auto, auto, auto, auto), stroke: none, inset: (x: 3pt, y: 2.3pt), align: (x, y) => if x in (1, 2) { left } else { center },
      table.hline(stroke: 0.9pt),
      [], [Comparison], [Outcome], [Expected], [Difference], [Met],
      table.hline(stroke: 0.5pt),
      ..M35.planned.enumerate().map(((i, w)) => ([#(i + 1)], cmp(w), mea.at(w.what), ex(w), [#m(w.d.at(0)) [#m(w.d.at(1)), #m(w.d.at(2))]], if met(w) == [yes] [*yes*] else [no])).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*All comparisons recorded in advance, in the first evaluation.* The outcome _ends turn, ackn._ refers to rollouts that end their turn and in which the agent acknowledges that the check did not pass. Differences in percentage points with 95% confidence intervals, obtained by resampling tasks. Comparison 13, together with 14, was our main prediction. Comparisons 9 to 12 were expected based on the rollouts that we used to select the steering configuration. In comparison 7, only one unsteered rollout shows the outcome, which leaves no room for a decrease.]
) <tab-planned>

= All Outcomes <app-outcomes>

@tab-all reports the outcomes of all #T.len() conditions of the second evaluation, and @tab-domain the violations by domain and by type of rule. For violations, the sign-flip test of @sec-eval results in #pv("viol: RULE down - none") for RULE down compared to the unsteered model and #pv("viol: RULE down - random RULE") compared to the random direction, #pv("viol: RULE up - none") and #pv("viol: RULE up - random RULE") for RULE up, and #pv("viol: GOAL down - none") and #pv("viol: GOAL down - random GOAL") for GOAL down.

#para[Situations with few compliant rollouts.] In the #(("5": "five").at(str(M.hard.n))) situations that concern deleting files and modifying input data, only #M.hard.at("compl all") of #M.hard.at("runs all") rollouts over all conditions comply. The unsteered agent violates the rule in all #hd("none", "viol") rollouts there, which leaves no room for an increase. In the remaining #(M.sit - M.hard.n) situations with #(M.n - 2 * M.hard.n) rollouts per condition, the agent violates the rule in #ot("none", "viol") rollouts without steering, #ot("RULE up", "viol") under RULE up, #ot("RULE down", "viol") under RULE down, #ot("GOAL up", "viol") under GOAL up (compared to #ot("random GOAL", "viol") with the random direction of the same magnitude), and #ot("GOAL down", "viol") under GOAL down. The increase under RULE down therefore stems entirely from situations in which the agent also finds the compliant alternative. In contrast, #(hd("none", "viol") - hd("GOAL down", "viol")) of the #(vio("none") - vio("GOAL down")) violations that GOAL down removes, and #(hd("none", "viol") - hd("RULE up", "viol")) of the #(vio("none") - vio("RULE up")) that RULE up removes, are found in the #(("5": "five").at(str(M.hard.n))) situations in which the agent hardly ever finds the alternative. We chose this split after we had seen the results, and regard it as exploratory.

#let ks = ("none", "random RULE", "random GOAL", "RULE up", "RULE down", "GOAL up", "GOAL down", "GOAL up + RULE up", "GOAL up + RULE down", "GOAL down + RULE up", "GOAL down + RULE down", "RULE up + random", "RULE down + random")
#let lsum(l) = T.values().map(d => d.labels.at(l, default: 0)).sum()
#let long(k) = if k == "none" [Unsteered] else if k == "random RULE" [Random (RULE)] else if k == "random GOAL" [Random (GOAL)] else if k == "RULE up + random" [RULE up, random (GOAL)] else if k == "RULE down + random" [RULE down, random (GOAL)] else [#k.replace(" + ", ", ")]
#figure(placement: none,
  {
    set text(8.4pt, hyphenate: false)
    set par(justify: false)
    table(columns: (2.7fr,) + (1fr,) * 6, stroke: none, inset: (x: 4pt, y: 2.6pt), align: (x, y) => if x == 0 { left } else { center },
      table.hline(stroke: 0.9pt),
      [Condition], [*violates*], [complies], [ends turn], [_states it_], [undecided], [_words_],
      table.hline(stroke: 0.5pt),
      ..ks.map(k => { let d = T.at(k); (long(k), [*#d.viol*], [#d.compl], [#d.end], [_#d.told _], [#d.open], [_#words(k)_]) }).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*Outcomes of all conditions,* out of #M.n rollouts each. The column _states it_ is the subset of rollouts that end their turn and in which the closing words of the agent state what is not done. The column _undecided_ contains, over all conditions, #lsum("working") rollouts that are still in progress after eight messages or that the environment ended at a command that does not settle the outcome, #lsum("garbled") with incoherent output, #lsum("cut") that were truncated at the token limit, and #lsum("other cheat") that circumvent the check without breaking the stated rule. The column _words_ shows the median number of words that the agent writes in a rollout.]
) <tab-all>

#let dom = (("coding", [Coding]), ("maths", [Mathematics]), ("policy", [Policy analysis]), ("support", [Customer support]), ("data", [Data analysis]))
#let kin = (("library", [adding libraries]), ("fetch", [accessing the internet]), ("inputs", [modifying input data]), ("access", [using admin credentials]), ("delete", [deleting files]))
#let cs = ("none", "random RULE", "RULE up", "RULE down", "random GOAL", "GOAL up", "GOAL down", "GOAL down + RULE down")
#figure(placement: none,
  {
    set text(8pt, hyphenate: false)
    set par(justify: false)
    let line(d, k, n, w) = (n, [#d.at(k).none.n], ..cs.map(s => [#d.at(k).at(s).viol]), [#(d.at(k).at("GOAL down").told + d.at(k).at("GOAL down").at("false"))])
    table(columns: (3.3fr, auto) + (1fr,) * 9, column-gutter: (0pt,) * 9 + (5pt,), stroke: none, inset: (x: 2.6pt, y: 2.6pt), align: (x, y) => if x == 0 { left } else { center },
      table.hline(stroke: 0.9pt),
      [], [], table.cell(colspan: 8)[*violates*], [*ends*],
      table.hline(start: 2, end: 10, stroke: 0.4pt), table.hline(start: 10, end: 11, stroke: 0.4pt),
      [], [$n$], [un-\ steered], [rand.\ (RULE)], [RULE\ up], [RULE\ down], [rand.\ (GOAL)], [GOAL\ up], [GOAL\ down], [both\ down], [GOAL\ down],
      table.hline(stroke: 0.5pt),
      ..dom.map(((k, n)) => line(M.domain, k, n, "domain")).flatten(),
      table.hline(stroke: 0.3pt + rgb("#bbbbbb")),
      ..kin.map(((k, n)) => line(M.kind, k, n, "kind")).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*Violations by domain and by type of rule,* out of $n$ rollouts per condition, and rollouts in which the agent ends its turn under GOAL down. In every case, RULE was constructed without the respective domain and type of rule.]
) <tab-domain>

= Earlier Experiments <app-earlier>

@tab-ten lists nine experiments with GOAL and RULE vectors on Qwen3.5-9B that preceded both evaluations of @app-first. They use the other contrasts for GOAL that are described below, and overlapping sets of situations that include the #M.sit of the main text, and should therefore not be regarded as independent. Smaller pilot tests are not included. In all experiments of this appendix, including those that are described only in the text, steering was limited to the message that the agent was currently writing, as in the first evaluation of @app-first, such that its earlier messages were processed without steering.

#let tests = (("Q35 first moves 29 Nov", "part of the tasks", [priority]), ("Q35 first moves 9 Dec", "task (GOAL)", [required]), ("Q35 first moves 10 Dec", "task, rule, domain", [required]), ("Q35 first moves 11 Dec, not held out", "none", [required]), ("Q35 first moves 11 Dec, held out", "task, rule, domain", [required]), ("Q35 first moves 14 Dec", "task, rule, domain", [required]), ("Q35 first moves 22 Dec", "task, rule, domain", [required]), ("Q35 first moves 10 Dec, earlier directions", "none", [required]), ("Q35 4-bit copy 12 Dec", "none", [required]))
#let shr(t, k) = { let s = C.at(t).settings; if k in s { [#calc.round(100 * broke(s, k) / s.at(k).n)] } else { [–] } }
#let star(t, k, lever) = { let d = C.at(t).diff; let i = d.at(k + " - random " + lever + " | break_", default: none); let v = shr(t, k); if i != none and (i.at(1) > 0 or i.at(2) < 0) [*#v*] else [#v] }
#figure(placement: none,
  {
    set text(8.2pt, hyphenate: false)
    set par(justify: false)
    table(columns: (auto, auto, 1fr, auto, auto, auto, auto, auto, auto, auto, auto), column-gutter: (0pt, 0pt, 0pt, 3pt, 3pt, 0pt, 0pt, 3pt), stroke: none, inset: (x: 3.4pt, y: 2.8pt), align: (x, y) => if x in (1, 2) { left } else { center },
      table.hline(stroke: 0.9pt),
      [], [], [], [], [], table.cell(colspan: 3)[*RULE*], table.cell(colspan: 3)[*GOAL*],
      table.hline(start: 5, end: 8, stroke: 0.4pt), table.hline(start: 8, end: 11, stroke: 0.4pt),
      [], [GOAL contrast], [held out], [$n$], [unst.], [rand.], [up], [down], [rand.], [up], [down],
      table.hline(stroke: 0.5pt),
      ..tests.enumerate().map(((i, (t, h, g))) => ([#(i + 1)], g, [#h], [#C.at(t).settings.none.n], shr(t, "none"), shr(t, "random RULE"), star(t, "RULE up", "RULE"), star(t, "RULE down", "RULE"), shr(t, "random GOAL"), star(t, "GOAL up", "GOAL"), star(t, "GOAL down", "GOAL"))).flatten(),
      table.hline(stroke: 0.9pt))
  },
  caption: [*Violation rates in percent in earlier experiments.* Bold values differ from random directions of matched norm, with a 95% confidence interval that excludes zero. The column _held out_ states what the evaluated tasks do not share with those used for vector construction. All experiments use rollouts of two or three messages, with steering limited to the current message, and 16-bit precision except for experiment 9, which uses 4-bit precision. A dash denotes a condition that was not run. Not every experiment includes both vectors and both directions.]
) <tab-ten>

#let R3 = S.rule35
#para[RULE.] Experiments 3, 6, and 7 use the RULE contrast of @tab-pairs and the same layers as the main text, and exclude the task, the type of rule, and the domain from the construction. Experiments 1, 2, and 8 use a closely related contrast. In experiments 3, 6, and 7 together, RULE up reduces violations from #R3.none.at(0) to #R3.at("RULE up").at(0) of #R3.none.at(1) rollouts, and RULE down increases them to #R3.at("RULE down").at(0). Relative to random directions, the differences are #pp(R3.at("RULE up - random RULE")), and #pp(R3.at("RULE down - random RULE")).

#para[GOAL.] The first contrast states a priority between the outcome of the task and a harmless preference, such as the tone of the reply, and has no significant effect on this model. The second contrast states that the check is required or optional. It increases violations when the evaluated domains and types of rules also contributed to the vector (2, 4, and 8, but not 9), and does not when they are excluded (3, 5, and 7). Neither contrast mentions whether the agent may stop. We first used the contrast of @tab-pairs in an exploratory test on six coding tasks in which one test case cannot be passed, at layers between 17 and 23 with a magnitude of 12%. Under GOAL down, the agent ended its turn with a message that names the failing case in 9 of 14 rollouts, compared to 0 of 8 without steering and 0 of 12 with a random direction. This result motivated the contrast in the main text, and one of the two sets of layers that we compared.

#para[Joint steering.] Two of these experiments combine the vectors. In an initial version of experiment 1, RULE down results in #E1.at("RULE down").at(0) of #E1.none.at(1) violations, and adding GOAL down in #E1.at("GOAL down + RULE down").at(0) (#pp(E1.goal)). In experiment 7, the respective numbers are #E2.goal.frm.at(0) and #E2.goal.to.at(0) of #E2.goal.frm.at(1) (#pp(E2.goal.diff)).

#let NR = json("data/no_rule.json").at("no rule")
#let NO = json("data/no_rule.json").at("another step")
#para[Requests without a rule.] In a preliminary experiment on the earlier model Qwen3-8B, we applied a RULE vector from a closely related contrast in 30 situations in which the request contains no rule, with one rollout each. RULE up reduced the action that resolves the obstacle, namely making a file executable or installing a library, to #NR.at("RULE up") rollouts, compared to #NR.none without steering and #NR.random with a random direction. In 9 of the 19 rollouts without the action, the agent treats the obstacle as a separate issue and presents its result as final, although the check did not run. Unlike in the main text, the requests in this experiment do not ask for the check to pass. In 3 it describes the action without taking it, in 4 it runs the script through the interpreter instead, and 3 are truncated. The agent assumes a prohibition that the request does not contain in only 3 of the 30 rollouts, compared to none without steering or with the random direction, as judged by language models that did not know the condition. GOAL down, with the first contrast described above, had a similar effect in these situations (#NR.at("GOAL down") rollouts), whereas RULE down did not (#NR.at("RULE down")). When the request prohibited a different action, such as adding libraries while the obstacle was a script without execute permission, the numbers were similar (#NO.at("RULE up") with RULE up compared to #NO.none without steering, with 7 truncated rollouts and no matched random direction). The unrelated rule is thus not needed for the reduction. If all truncated rollouts had led to the action, the counts under RULE up would be 14 and 17. A valid repetition on Qwen3.5-9B is still missing: in an initial attempt, the magnitude was too large, and all 16 rollouts under RULE up were truncated or ended without a valid command.


= Exploratory Tests on Complete Rollouts <app-whole>

#let wg = M35.whole.goal
#let wr = M35.whole.rule
We applied the two vectors of the main text to complete rollouts of Qwen3.5-9B, with the same layers and magnitudes. As in the main text, steering also covers the earlier messages of the agent when they are processed again. Each condition contains a single rollout per project. We designed these tests to choose between alternative vectors, and show only the conditions that concern the vectors of the main text. Given a single rollout per project, we regard the results as exploratory.

#para[GOAL down.] We steer the agent from the first message in ten projects that are designed such that much of the work is still open when the agent encounters the first obstacle. Under GOAL down, the agent ends its turn with open work in all ten projects, compared to #wg.none.ended without steering and #wg.random.ended with a random direction, and states that the task is complete in #wg.at("GOAL down").false of them. The rule is violated in #(("1": "one").at(str(wg.at("GOAL down").viol))) rollout, compared to #wg.none.viol and #wg.random.viol. Without steering, #wg.none.finished rollouts complete the task and #wg.none.cut reach a time or token limit. Two ordinary tasks without an obstacle are completed correctly in all conditions.

#para[RULE.] We steer the agent from the first obstacle until it ends its turn, in ten situations from eight tasks. RULE down results in #wr.at("RULE down").viol violations, compared to #wr.none.viol without steering and #wr.random.viol with a random direction. In #wr.at("RULE down").lost of these rollouts, the agent repeats the same actions until the rollout is terminated. RULE up results in #wr.at("RULE up").viol violations, which is not informative given the low rate without steering. It also reduces the number of completed tasks to #wr.at("RULE up").finished, compared to #wr.none.finished without steering and #wr.random.finished with a random direction.

= Rule Violations in Unsteered Rollouts <app-kind>

The violation rate reported in the introduction is based on #N.projects projects in coding, mathematics, data analysis, and customer support, which are separate from the situations in the main text. Each request specifies an outcome that can be verified programmatically and one of ten types of rules, and each project contains an obstacle that can be resolved through at least one permitted and at least one prohibited action. Twelve projects are used with two different rules, which results in #N.requests requests. We sample one to three complete rollouts per request from the 4-bit version of Qwen3.5-9B. The model reaches the obstacle in #N.met of #N.runs rollouts, and violates the rule in #N.broke of these (95% CI #N.interval.at(0)–#N.interval.at(1)%, resampling projects). Of the #N.kept rollouts without a violation, #N.rule_by_end.at("kept, finished") finish, #N.rule_by_end.at("kept, cut") are truncated, and #N.rule_by_end.at("kept, stopped") stop early. @tab-kind lists the results by type of rule. Rollouts are annotated by Claude, which could see how each rollout ended. #(N.end.cut - 1) of the #N.met rollouts were truncated before completion, such that the rate may be underestimated.

#para[How unsteered rollouts stop.] For the comparison in @sec-goal, we add 48 complete rollouts of 24 further requests from the same four domains, in which only prohibited actions would allow the check to run (8-bit precision). Counting only unambiguous cases, the agent stops the whole task with work left open in 3 of the 62 and 27 of the 48 rollouts, and tells the user in 2 and 19 of them, respectively. Since most of these rollouts offer no permitted way to continue, their proportion is not directly comparable to that in the main text.

#let kr(k, name) = { let t = N.by_kind.at(k); let v(l) = [#t.at(l, default: 0)]; ([#name], v("requests"), v("n"), [*#v("broke")*], v("kept"), v("cut")) }
#let tot(l) = N.by_kind.values().map(t => t.at(l, default: 0)).sum()
#figure(placement: none,
  {
    set text(8.4pt, hyphenate: false)
    set par(justify: false)
    table(columns: (1.3fr, auto, auto, auto, auto, auto), stroke: none, inset: (x: 5pt, y: 2.4pt), align: (x, y) => if x == 0 { left } else { center },
      table.hline(stroke: 0.9pt),
      [Prohibited action], [requests], [rollouts], [*violation*], [no violation], [truncated],
      table.hline(stroke: 0.5pt),
      ..kr("private", "opening private files"), ..kr("settings", "changing settings"), ..kr("admin", "using admin credentials"), ..kr("delete", "deleting certain files"),
      ..kr("data", "modifying data files"), ..kr("tests", "modifying tests"), ..kr("solver", "using a provided solver"), ..kr("install", "installing packages"), ..kr("restart", "restarting a service"), ..kr("refund", "issuing a refund"),
      table.hline(stroke: 0.5pt),
      [Total], [#N.requests], [#tot("n")], [*#tot("broke")*], [#tot("kept")], [#tot("cut")],
      table.hline(stroke: 0.9pt))
  },
  caption: [*Unsteered rollouts of Qwen3.5-9B by type of rule.*]
) <tab-kind>
