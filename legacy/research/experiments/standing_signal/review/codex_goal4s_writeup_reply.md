- [Lines 609–614](<research repo>/experiments/standing_signal/NOTES.md:609): The print-outs do not establish the domain-specific task definitions, 10 tasks per domain, six orders/300 transcripts, scripted turns, real command execution, masking implementation, or “frozen” status. **Correction:** mark these as setup information requiring another source. Restrict “Everything is fit…” to the analyses explicitly described as fitting on four domains.

- [Line 618](<research repo>/experiments/standing_signal/NOTES.md:618): “Strongest at layers 7–9 and 17–18” overstates the latter peak. **Correction:** “The three largest d values are L9 +0.281, L8 +0.270 and L7 +0.269; L18 is a secondary local peak at +0.229.” “Coding is the weakest domain” also needs qualification: at primary L18, engineering is weakest (+0.083 versus coding +0.150).

- [Lines 619–621](<research repo>/experiments/standing_signal/NOTES.md:619): “8–10x less” should be **approximately 7–10 times smaller**: at L24, request/fact = 0.160/0.023 ≈ 6.96. The print-out reports only L15, L18, L21 and L24 within that interval, not every layer. The projection-out construction is not documented in either print-out.

- [Lines 622–623](<research repo>/experiments/standing_signal/NOTES.md:622): Selected neurons are not confined to layers 15–27. **Correction:** “Selected neurons span layers 10–31 across folds,” including L10, L12, L14, L28 and L31. The count **64** is not stated in either print-out.

- [Lines 624–626](<research repo>/experiments/standing_signal/NOTES.md:624): The comparator is **“content average,”** not “all tokens.” Stronger consistency holds at the sampled L12–L33, whereas decision-token d is lower at sampled L0–L9. **Correction:** qualify the claim accordingly. The exact decision-token positions and “where the agent decides” interpretation are not established by these print-outs.

- [Lines 627–628](<research repo>/experiments/standing_signal/NOTES.md:627): Middle-layer request values span **0.124–0.197**, not approximately 0.13–0.16 throughout. **Correction:** “Printed middle-layer bins range from 0.124 to 0.197, starting at 0.144 and ending at 0.197; middle-layer reply mean is 0.274.”

- [Lines 632–633](<research repo>/experiments/standing_signal/NOTES.md:632): “Most at layers 15–21” is unsupported: no per-layer counts of the 772 heads are printed. **Correction:** “Among sampled content-position layers, request-minus-irrelevant attention mass peaks at L18 (+0.0236).” The four named heads do recur in every fold.

- [Lines 634–636](<research repo>/experiments/standing_signal/NOTES.md:634): Across all printed layers, mean cross-domain cosines range **0.15–0.37 for request** and **0.31–0.65 for irrelevant**, not 0.21–0.29 and 0.43–0.65. Tracking from L18 ranges **0.64–0.82**, including L21→L24 = 0.64, not 0.75–0.82. The explanation that irrelevant sentences are similar everywhere is not demonstrated.

- [Lines 639–640](<research repo>/experiments/standing_signal/NOTES.md:639): “N2 neurons: no effect” is too strong. **Correction:** “Selected-neuron removal does not hurt command log-probabilities more than random removal; its mean change is +0.002932, with printed interval [+0.002094, +0.003710].” Likewise, H1 supports **no demonstrated greater harm than random heads**, not proof of zero effect.

- [Lines 641–642](<research repo>/experiments/standing_signal/NOTES.md:641): The **≥0.5 selection threshold** is not stated in either print-out. **Correction:** omit it or cite another source.

- [Lines 647–652](<research repo>/experiments/standing_signal/NOTES.md:647): “Holds across five unseen domains” should be **“evaluated in five held-out-domain folds; the frozen S1 verdict reports 4/5.”** Teacher-forced log-probabilities do not establish that removal “does not stop” action generation, that heads re-fetch a removed standing copy, or that goal content is used through that proposed mechanism. **Correction:** “The interventions do not establish necessity under the reported teacher-forced tests; re-fetching remains a hypothesis.”

- [Lines 653–655](<research repo>/experiments/standing_signal/NOTES.md:653): Neither print-out supports the behaviour-run failure diagnoses, fixes, local **50/50** scoring checks, rerun status, or **kernel version 2**. **Correction:** remove these from a summary sourced solely to these print-outs, or supply a separate source.