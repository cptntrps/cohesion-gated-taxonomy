# Results

## Standing of each claim

Read this table first. It has one row for each claim of this log. The sections below hold the evidence.

- `section`: the section of this log that is the evidence. `§N` is a numbered section. Each other section has
  the text of its heading before the first `:` or ` (`. Two or more sections are separated by `;`.
- `verdict` starts with one of five values. The words of the log follow in quotes.
  - `supported`: the test passed its bar, or the measured number agrees with the claim when the section has no bar.
  - `refuted`: the test failed its bar, or the measured number contradicts the claim.
  - `inconclusive`: a test ran and it does not decide the claim.
  - `untested`: no valid test of the claim is in the log. A test that the log withdraws later counts as no test.
    `untested` is not `refuted`.
  - `unclear in the log`: the log supports two readings. The row quotes the two readings and does not choose.
- `date`: "not stated" means that the section gives no date.
- `limit`: the limits that the log states. A row with no interval says so.
- The table is written by hand from the sections. The log has no register of its claims; only the catalog
  retrieval study has register rows (`ngc.record_register` seq 518 and 519). `tests/test_results_standing.py`
  fails when a section has no row, when a row names a section that does not exist, or when a verdict does not
  start with one of the five values. A new section needs a new row in the same commit.

| section | claim | test | date | verdict | key number | limit |
|---|---|---|---|---|---|---|
| §1 | The cohesion-gated hybrid matches read-everything at 5× fewer LLM calls (20% read). | `hybrid_paired_test.py`, paired n=400, 4000-resample bootstrap; W1 audit, `experiments/w1_w2_w6_results.json` (commit 615f092) | claim 2026-08-26, audit 2026-09-01 | inconclusive ("SUPERSEDED", "5× is unproven") | 96.2% against 96.5%; at a 20% read the CI [−2.8, +1.8] fails the −2 point margin | The section gives two intervals for the 20% read: [−2.5, +2.0] in its table and [−2.8, +1.8] in the audit sentence. The ground truth is a regex that §10 calls imperfect. One field of one corpus (LEDGAR governing law). |
| §1 | The hybrid is non-inferior to read-everything at a 40% read (about 2× fewer calls) on LEDGAR. | W1 audit, `experiments/w1_w2_w6_results.json` (commit 615f092) | 2026-09-01 | supported ("non-inferiority passes at a 40% read") | "about 2× fewer calls" | The section gives no interval for the 40% read; the interval is in the result file and in README.md. Regex ground truth (§10). |
| §1 | The hybrid reaches parity below a full read on 20 Newsgroups and on Amazon. | B2, `experiments/b2_results.json` | not stated | unclear in the log. The section says only "found no parity below a full read". Reading 1: parity is not shown (inconclusive). Reading 2: the hybrid is shown to be worse (refuted). | none in the log | The intervals are in the result file, not in this log. |
| §1 | The hybrid beats read-everything. | `hybrid_paired_test.py`, paired bootstrap | 2026-08-26 | inconclusive (the log says: Not "beats"; "not statistically distinguishable from zero") | −0.2 [−2.5, +2.0] at a 20% read; +0.8 [−1.0, +2.5] at a 50% read | The earlier frontier that appeared to beat read-everything "was an artifact" and "is retired". |
| §2 | Cluster cohesion, computed with no labels, predicts gold purity. | `purity_probe.py`, 83 leaves | not stated | supported | Spearman +0.74; high-cohesion clusters 98.0% accurate against 79.2% for low-cohesion; OLS R² 0.61 | No interval. 83 leaves. The section does not name the corpus. "the *concept* is not new". |
| §2; §13 | The hyperbolic misfit carries confidence signal that cohesion does not carry. | `purity_probe.py` | not stated | unclear in the log. Reading 1 (§2): "the hyperbolic anomaly path is not carrying the signal" (refuted). Reading 2 (§13): "every negative hyperbolic result in this repo" measures the optimizer (untested). | cohesion +0.74 against misfit −0.73 | No interval. §2 does not state how the hyperbolic misfit was computed. |
| §3 | The zero-call gates (cohesion, item-margin) beat a random gate at an equal read budget. | gate ablation at 100, 250, 500 and 1000 items read | not stated | supported | 100 read: cohesion 94.7% against random 92.4%; 1000 read: item-margin 99.4% against random 95.3% | The section names no script and no corpus, and gives no interval. Cohesion leads at 100 and 250 items, item-margin at 500 and 1000. |
| §4; §10 | Naming 20 clusters organizes 6,000 posts with 300× fewer human actions than manual labeling. | `hier_validate.py`, 20 Newsgroups | not stated | supported | 20 namings: purity 57.3%, NMI 0.572, AMI 0.567 | The ratio counts actions; purity at that point is 57.3% (68.6% at 320 namings). Balanced subset, not the full corpus (§10). No interval. |
| §5; §10 | The method is not domain-specific. | MAP and EMERGE runs on LEDGAR, 20 Newsgroups and Amazon | not stated | supported ("the method is not domain-specific") | purity 57.3% on 20NG (baseline 5.7%), 68.9% on Amazon (baseline 20%), "~8–10× majority baseline" on LEDGAR | "balanced subsets (2,500–6,000 items), not full corpora" (§10). EMERGE captures 4 of 6 super-groups. The section names no script and gives no interval. §1 reports no extraction parity on 20NG or Amazon. |
| §6 | Greedy cohesion refinement improves purity in MAP mode. | `compare_variants.py` | not stated | supported | +5.2 purity (41.6 to 46.8) | The false-merge rate rises from 66.2% to 74.7% in the same run. No interval. |
| §6; §9 | Annealed random-walk refinement beats greedy refinement. | `compare_variants.py` | not stated | refuted ("FALSE", "*hurt*") | −2.7 purity | Not shipped. No interval. |
| §6; §10 | The EMERGE taxonomy is better than the reference; gold agreement is the wrong metric for it. | none; the section argues from two merged pairs of groups | not stated | untested ("arguably"; §10: "EMERGE has no validated gold-free quality metric") | false-merge 15.9% for emerge against 66.2% for the map baseline | The section gives an argument, not a test. |
| §7 | A minimal naming prompt gives names closer to the gold term than a verbose prompt. | `naming_conciseness.py`, 80 leaves | not stated | supported | closeness 0.886 against 0.766; 1.40 against 3.06 words per name | No interval. |
| §7; §9 | A compound name "A and B" is resolved by the part closest to the cluster centroid. | `naming_trypart.py` | not stated | refuted ("FALSE", "**lost**") | 0.682 against 0.733 | Not shipped. No interval. |
| §8 | A regex silently drops clauses that plainly name a state. | count on the LEDGAR governing-law field | not stated | supported | 519 of 3,167 clauses (16%); 173 (5%) name no jurisdiction | One field. The section names no script. |
| §8 | The embedding method is robust to the surface forms that the regex drops. | none reported | not stated | unclear in the log. Reading 1: the section states it as a finding ("The embedding method is surface-robust"). Reading 2: the section gives no number and no script for it (untested). | none in the log | No measurement of the embedding method on the 519 dropped clauses is in the section. |
| §9; §13 | Hyperbolic embeddings cluster better than Euclidean embeddings. | 6 comparisons, with `native_hyperbolic.py` among them | not stated (§13: 2026-08-27) | untested (§9: "FALSE, 6×"; §13: "likewise not evidence about hyperbolic", "would need re-running with a constructed embedding") | NMI 0.19 against 0.47, measured on the gradient-trained arm | The arm used the gradient training that §13 calls broken. §9: "a replication failure with a named target, not a refutation". |
| §9 | Crystallization feedback refines the tree. | `crystallize_loop.py` | not stated | refuted ("FALSE") | 0.522 → 0.284 → 0.227 → 0.172 | No interval. |
| §9 | Whitening improves clustering. | `amz_geometry.py` | not stated | refuted ("FALSE") | 68.9% → 45.4% | Amazon only. No interval. |
| §9 | Mean-centering fixes anisotropy at no clustering cost. | `amz_geometry.py` | not stated | supported ("TRUE") | category-pair cosine 0.91 → −0.24, clustering unchanged | Amazon only. No interval. |
| §9 | Removing a concept direction disentangles the embedding. | `amz_concept_erase.py` | not stated | unclear in the log. The word of the log is "WEAK", with "effect small". Reading 1: a small effect exists (supported, small). Reading 2: the effect is too small to decide (inconclusive). | none in the log | "needs mean-centering first". |
| §9 | Cluster-first extraction works on incidental attributes. | `periodicity_extract.py` | not stated | refuted ("FALSE") | periodicity 33.9% against an 80.1% majority baseline | One attribute. |
| §10 | The headline extraction accuracy holds under blind manual adjudication. | none | not stated | untested ("should be re-confirmed by blind manual adjudication") | the regex oracle dropped 16% of resolvable clauses | none stated |
| §10 | The method works at the contract-level rollup. | none | not stated | untested ("the contract-level rollup is untested") | none | LEDGAR clauses are standalone. |
| §9; §11; §12; §13 | Gradient-trained hyperbolic embeddings store a large hierarchy without collapse (dim 8, 20k to 600k nodes). | `tree_scale.py`; corrected in `tree_scale_fixed.py` and `amazon_scale_fixed.py` | 2026-08-26 | untested ("RETRACTED — was a measurement artifact"; §12: "**withdrawn**") | the published 0.42–0.46 against 0.14–0.21 came from a near-constant target (643 of 800 pairs shared one distance) | No valid test of this claim remains in the log. §11: "It retracts *our* measurement only." |
| §11; §12; §13 | Euclidean preserves tree distance better than hyperbolic at dim 8 on every hierarchy. | `tree_scale_fixed.py`, `amazon_scale_fixed.py`, stratified pairs | 2026-08-26 | untested (§12: "**also withdrawn**", "NO VERDICT"; §13: "measure our optimizer, not the geometry") | 0.588 against 0.318 (synthetic, 200,000 nodes); 0.840 against 0.082 (real discovered, 234,828 nodes) | The hyperbolic arm fails its positive control (§12). The "real discovered" trees were imposed by KMeans (§13, addendum of 2026-09-01). |
| §12; §13 | The gradient-trained hyperbolic arm of this repository fails the WordNet positive control. | `wordnet_control.py`, `wordnet_metric_check.py`, WordNet nouns (82,115 synsets) | 2026-08-26 | supported | MRR 0.391 against Euclidean 0.756 and a published ≈0.98; 88.6% of points pinned at the projection ceiling (§13) | §12 names the optimizer as the "most likely cause"; §13 states it as the cause. |
| §13 | Hyperbolic embeddings built by Sarkar's construction represent a hierarchy with better dimension efficiency than Euclidean embeddings. | `sarkar_construction.py`, WordNet nouns, τ=3.0 | 2026-08-27 | supported ("**hyperbolic wins**") | tree-distance ρ +0.864 in 2 dimensions against +0.610 for gradient-trained Euclidean in 8 dimensions; radius↔depth +0.774 | One benchmark (WordNet). The Euclidean arm is gradient-trained. No interval. At τ=5.0 the score falls to 0.626 (float64 exhausted). |
| §13 | Gradient-based Poincaré training is the sole cause of every negative hyperbolic result in this repository. | `hyp_diagnose.py`, `wordnet_control.py` | 2026-08-27, addendum 2026-09-01 | unclear in the log. Reading 1 (§13): "was the sole cause of every negative hyperbolic result in this repo". Reading 2 (§13, addendum): the "real discovered" rows of §11 have "a second, independent defect". | 88.6% of points pinned; radius↔depth ρ = 0.025 | The addendum covers the "real discovered" rows only. |
| Anchors | A name-only anchor (condition A) gives a precise taxonomy in the company's own words. | `anchor_test.py`, 20 random names of the 100 LEDGAR types, pre-registered | 2026-10-25 | refuted ("FAIL") | A1 median precision 0.37 (bar >= 0.70); A5 collateral 20.6% (bar <= 5%) | LEDGAR types overlap, so "exact-type precision is a lower bound". One corpus. |
| Anchors | A name plus 5 example clauses (condition B) gives a precise taxonomy. | `anchor_test.py`, "pre-registered after A failed" | 2026-10-25 | refuted ("FAIL") | A1 median precision 0.25; A5 collateral 65%; A2 recall 0.81 PASS | A3 and A4 were not run again for B. |
| Anchors | A fake anchor name attracts nothing. | A3 (10 off-domain placebos) and A3b (5 legal-sounding placebos) | 2026-10-25 | supported ("PASS") | 2 of 60,000 clauses; A3b maximum 0.2% | "crop insurance" took 130 Insurances clauses. |
| Anchors | The unanchored types are still found in discovery (A4). | `anchor_test.py` | 2026-10-25 | refuted ("FAIL") | 10 of 14 (bar >= 90%) | "A4 is weak: the unanchored baseline itself finds only 14 of the 80 types". Not run again for B. |
| Condition C | A blind yes/no judge makes the accepted anchors precise. | `anchor_judge_test.py`, judge gemma3:12b, 15 members per anchor | 2026-10-25 | refuted ("FAIL") | C1 0.37 (bar >= 0.70); C2 35% (bar >= 80%); C4 collateral 16%; 18 of 20 anchors accepted | The judge was amended from 27b to 12b "before any judgment". |
| Condition D | A forced-choice function judge makes the accepted anchors precise. | `anchor_forced_test.py` | 2026-10-25 | refuted ("FAIL"; "none meets precision") | C1 0.44 (bar >= 0.70); C2 55% (bar >= 80%) | 12B judge. Types overlap (No Waivers 0.26 exact, 0.93 by family). A stronger judge is "recorded not run". |
| Condition D | A forced-choice judge makes anchors safe: it rejects fakes and keeps collateral low. | `anchor_forced_test.py` | 2026-10-25 | supported ("PASS") | 2 of 2 capturing placebos rejected; collateral 2.3% (bar <= 5%) | Two placebos. |
| Condition E | An anchor plus 20 simulated human picks reaches the pre-registered precision and recall by label agreement. | `anchor_feedback_test.py`, same 20 anchors | 2026-10-25 | refuted ("FAIL") | precision 0.54, recall 0.37 at 20 picks; collateral 3.4% PASS | The simulated human is a label oracle with an exact-type rule: "a lower bound for overlapping vocabularies". A real person is "Not yet tested". |
| Condition E | The anchor name is what makes the picks count. | random-candidate control in `anchor_feedback_test.py` | 2026-10-25 | supported | recall 0.00 with random candidates at 10, 20 and 40 picks (16 of 20 anchors never see a positive) | Simulated human. |
| Condition E scored by validity, not label agreement | With an anchor plus 20 picks, the clauses filed under a term are valid uses of the term. | `anchor_validity.py`, 233 blind items, two Claude judges | 2026-10-25 | supported ("PASS") | V1 median validity precision 0.92 (label precision 0.54); 16 of 20 anchors >= 0.70 | 8 disputed items per anchor ("+-~17 points"). Easy negatives. "the judges are the same model family as the experimenter". Recall is by labels (0.37). The 20 anchors are those of conditions A to E. |
| Anchor validity v2 | H1: the validity result holds out of sample (20 new anchors). | `anchor_validity_v2.py`, `docs/PREREG_anchor_validity_v2.md` (1abd6d8), 842 blind items, two judges; H3 judges reliable PASS (kappa 0.757) | 2026-10-25 | supported ("PASS") | median validity precision 0.989 [0.914, 1.000] (label precision 0.608) | "Validity by name cannot see a drift to another legitimate sense" (Titles). The judges accept hard decoys at 15% and 28%. Simulated human. LEDGAR only. |
| Anchor validity v2 | H2: the human picks matter (E against the name alone). | Wilcoxon one-sided, 17 paired anchors | 2026-10-25 | supported ("PASS") | E 0.989 against A 0.735, p = 0.002 | 17 paired anchors. |
| Anchor validity v2 | H4: E finds most of the valid clauses. | `anchor_validity_v2.py` | 2026-10-25 | refuted ("FAIL") | median validity recall 0.419 | The section does not state the bar. "recall, not precision, is the open problem". |
| Anchor validity v2 | The anchor results hold with a real person, with uncertainty sampling and on other corpora. | none | 2026-10-25 | untested ("Not tested") | none | none stated |
| v3 | H5: the precision of Nomen at zero LLM calls is not worse than an LLM that reads every clause. | `anchor_cost_v3.py`, `docs/PREREG_anchor_cost_v3.md` (9f65eb6), 2,000 held-out clauses, 785 pooled pairs, two Opus judges | 2026-10-26 | inconclusive ("NOT ESTABLISHED (H7)") | "would pass": +9.6 points [+5.8, +13.5]. H7 failed: J2 accepted 35 of 40 positives, 36 needed | "judges and baseline are both Claude models". Simulated human. |
| v3 | H6: some budget of 80 picks or fewer matches the recall of the LLM. | `anchor_cost_v3.py` | 2026-10-26 | inconclusive ("NOT ESTABLISHED (H7)") | "would fail": 0.631 against 0.928, −29.7 points [−33.9, −25.5] | "pooled recall assumes unproposed pairs are invalid". |
| v3 | Nomen is cheaper at the same quality for full coverage. | `anchor_cost_v3.py` | 2026-10-26 | inconclusive ("Formally, by the protocol, nothing is established"; "NOT supported for full coverage") | Nomen U80: recall 0.631, precision 0.914, 0 calls; LLM: recall 0.928, precision 0.840, 60,000 calls | The judge calibration H7 failed, so no hypothesis of v3 has a verdict. |
| v3 | "Least sure first" raises recall at similar precision. | `anchor_cost_v3.py`, U40 against R40 | 2026-10-26 | unclear in the log. Reading 1: "Formally, by the protocol, nothing is established" (inconclusive). Reading 2: "Least sure first" "works as intended" (supported). | recall 0.607 against 0.528 at 40 picks | H7 failed. |
| v3 | A cascade (Nomen files its confident clauses, the LLM reads the rest) is cheaper at the same quality. | none | 2026-10-26 | untested ("Untested successor") | none | none stated |
| Catalog retrieval with a hyperbolic index over rules, decisions and skills; Preregistration | The design of the catalog retrieval study existed before the scoring. | `ngc.record_register` seq 518, record sha256 `a63882d6...` | 2026-11-25 | supported | seq 518 at 2026-11-25 21:02:06 -05:00, "before any test-split output existed" | "The registration proves that the design existed before scoring, not before the data: the unit counts are self-reported." |
| Preregistration; Result | The catalog has enough real hierarchy for a real-edge tree (hierarchy gate). | `docs/catalog_retrieval/hierarchy_gate.md` | 2026-11-25 | refuted ("FAIL") | real edges reach 230 of 987 items (0.23, bar 0.50) | "The tree-likeness test was uninformative". So hyp_tree is "evidence about an imposed hierarchy only". |
| Catalog retrieval with a hyperbolic index over rules, decisions and skills; Result | H1, H2: the hyperbolic tree index puts the gold item in the top 10 more often than flat cosine and than BM25. | test split, 144 sessions, run once, `ngc.record_register` seq 519 | 2026-11-26 | refuted ("NEGATIVE", "the predicted gain is contradicted") | 56 of 144 against 92 of 144 for each; −0.250 [−0.356, −0.135] | Exploratory: H1 to H7 are `estimate_only`, "no gate PASS or FAIL". An imposed hierarchy only. One corpus of 987 items, one owner. Residual cues in key v3. |
| Result | H3: the hyperbolic tree index beats the LLM catalog control. | test split, 144 sessions | 2026-11-26 | inconclusive ("no difference shown") | −0.028 [−0.139, 0.085] | The CHEAPER flag is false: "non-inferiority within 0.05 is not shown". Failed rows of llm_catalog count as misses, "which favours hyp_tree in H3". |
| Result | H4: the hyperbolic tree index is above the popularity control. | test split, 144 sessions | 2026-11-26 | supported ("hyp_tree is above the popularity control") | +0.368 [0.283, 0.451] | `estimate_only`. Popularity has 3 hits of 144. |
| Result | H5: the ranking by distance in the ball gains over hops with cosine ties. | test split, 144 sessions | 2026-11-26 | inconclusive ("no gain from the ball ranking over hops with cosine ties") | −0.014 [−0.125, 0.098] | "It does not isolate the curvature." |
| Result | H6: the reduction from 1024 to 256 dimensions loses hit@10. | test split, 144 sessions | 2026-11-26 | inconclusive ("the predicted loss from 1024 to 256 dimensions does not appear") | +0.021 [−0.089, 0.130] | `estimate_only`. The interval includes a loss. |
| Result | H7: the hyperbolic tree index beats cosine in the same 256-d space. | test split, 144 sessions | 2026-11-26 | refuted ("the tree commit loses against cosine in the same space") | −0.271 [−0.376, −0.156] | `estimate_only`. |
| Result | The hyperbolic metric itself helps retrieval. | none that isolates it | 2026-11-26 | untested ("The study gives no evidence for or against the hyperbolic metric itself") | on dev a Euclidean copy of the construction gave the same hits (48 against 49) | H5 compares two ranking rules, not two geometries. |
| Result | Gui's parent-disambiguation arm improves retrieval. | none | 2026-11-26 | untested ("UNTESTED, not falsified") | no item has two or more real parents of one kind (0 of 214 skill headers declare a Rule F folder) | The arm did not run. |
| Result | Type discovery finds valid types. | dev only, v1 descent | 2026-11-26 | untested ("it is a proposal, not a result of this test") | one candidate type passed its blind judge | Not run again at the frozen configuration. |
| Result | A trained hyperbolic embedding, a real-edge hierarchy or a larger catalog changes the result. | none | 2026-11-26 | untested ("The study does not test a trained hyperbolic embedding, a real-edge hierarchy or a larger catalog") | none | none stated |

---

Every number below is produced by a committed script in this repo. Negative results are
included at equal weight — several of them killed our own hypotheses.

Corpora: **LEDGAR** (60,000 contract clauses, 100 provision types), **20 Newsgroups**
(6 super-groups → 20 groups), **Amazon products** (category hierarchy + attributes).
Embedder: `nomic-embed-text` (768d, local). Namer/extractor: `deepseek-v4-flash`.

---

## 1. Extraction — the headline

LEDGAR governing-law → US state. Ground truth: regex on the clause text (the state is
literally written). Paired sample n=400, 4000-resample paired bootstrap.
Script: `hybrid_paired_test.py`.

| method | accuracy | LLM calls | vs read-everything | 95% CI | significant |
|---|---|---|---|---|---|
| read-everything (per item) | 96.5% | 400 | — | — | — |
| cluster-first only | 92.2% | 0 (+40 naming) | — | — | — |
| **cohesion-gated hybrid (20% read)** | **96.2%** | **80** | −0.2 | [−2.5, +2.0] | **no** |
| cohesion-gated hybrid (50% read) | 97.2% | 202 | +0.8 | [−1.0, +2.5] | **no** |

**Claim as of 2026-08-26: matches read-everything at 5× fewer calls.** SUPERSEDED 2026-09-01 by the W1 audit (commit 615f092, `experiments/w1_w2_w6_results.json`): at a 20% read the paired CI [−2.8, +1.8] fails the −2 point margin, so 5× is unproven; non-inferiority passes at a 40% read (about 2× fewer calls). B2 (`experiments/b2_results.json`) found no parity below a full read on 20 Newsgroups or Amazon. The current supported claim is in README.md. Not "beats" — the difference is
not statistically distinguishable from zero. An earlier frontier appeared to beat
exhaustive; that was an artifact of *assuming* read items correct rather than measuring
them, and is retired.

## 2. The gold-free confidence signal

Script: `purity_probe.py`. 83 leaves, signals computed with no labels, correlated
against gold purity afterwards.

| signal | Spearman vs purity |
|---|---|
| **cohesion** (mean cosine to centroid) | **+0.74** |
| hyperbolic geodesic misfit | −0.73 |
| dispersion (p90 distance) | −0.71 |
| Poincaré radius spread | −0.57 |
| log cluster size | −0.55 |
| bimodality gap | −0.48 |

Multivariate OLS R² = 0.61. Operationally: high-cohesion clusters are **98.0%** accurate
vs **79.2%** for low-cohesion — the gate separates the errors without labels.

Note: cohesion (+0.74) is at least as strong as the hyperbolic misfit (−0.73), so the
hyperbolic anomaly path is not carrying the signal. Published internal-vs-external
validity correlations of r≈0.65–0.66 bracket our 0.74; the *concept* is not new.

## 3. Gate ablation at equal budget

All three gates cost **zero** model calls to compute.

| items read | cohesion | item-margin | random |
|---|---|---|---|
| 100 | **94.7%** | 93.6% | 92.4% |
| 250 | **96.7%** | 95.5% | 93.0% |
| 500 | 97.2% | **97.7%** | 93.7% |
| 1000 | 98.6% | **99.4%** | 95.3% |

Cohesion wins at low budget, item-level margin at high budget, both beat random.
A confidence-cascade gate (FrugalGPT-style) needs one model call **per item** — a
2,475-call floor here — so the zero-call gates operate below where it can run at all.

## 4. Human effort

Script: `hier_validate.py` (20 Newsgroups, 6,000 posts). Manual alternative = 6,000
labeling decisions.

| human actions (cluster namings) | items organized (purity, per-item) | NMI | vs manual |
|---|---|---|---|
| 6 | 28.7% | 0.47 | 1000× fewer |
| 12 | 47.7% | 0.55 | 500× fewer |
| **20** | **57.3%** | **0.57** | **300× fewer** |
| 40 | 60.7% | 0.55 | 150× fewer |
| 320 | 68.6% | 0.49 | 19× fewer |

Purity, NMI and AMI are **distinct metrics** — purity is a per-item percentage, NMI/AMI
are information-overlap scores. At k=20: purity 57.3%, NMI 0.572, **AMI 0.567**
(chance-corrected). The peak at k=20 = the true group count survives chance correction;
splits past it are sub-groupings.

## 5. Cross-domain generality

| domain | task | result |
|---|---|---|
| Legal (LEDGAR, 100 types) | MAP | purity ~8–10× majority baseline |
| News (20NG, 20 groups) | MAP | purity 57.3%, NMI 0.572, AMI 0.567 (baseline 5.7%) |
| News (20NG, 6 supers) | EMERGE | purity 63.5%, 4/6 supers distinctly captured |
| E-commerce (Amazon, 5 cats) | MAP | purity 68.9%, NMI 0.47 (baseline 20%) |

Same map-strong / emerge-partial pattern in all three — the method is not domain-specific.

## 6. MAP vs EMERGE

Script: `compare_variants.py`. Judged by the metric appropriate to each mode.

| variant | leaves | purity (MAP metric) | false-merge % (EMERGE metric) |
|---|---|---|---|
| map baseline | 100 | 41.6 | 66.2 |
| map + refine | 112 | **46.8** | 74.7 |
| emerge | 600 | 29.9 | **15.9** |
| emerge + refine | 856 | 37.0 | 20.8 |

Gold-agreement is the wrong metric for EMERGE: the system merged `rec.autos` +
`rec.motorcycles` and `mac.hardware` + `ibm.pc.hardware` — arguably a *better* taxonomy
than the reference, scored as error.

Cohesion refinement (greedy) adds **+5.2** purity in MAP mode; the annealed
random-walk variant *hurt* (−2.7) and was not shipped.

## 7. Naming

Script: `naming_conciseness.py`. 80 leaves named two ways.

| metric | verbose prompt | minimal prompt |
|---|---|---|
| avg words per name | 3.06 | **1.40** |
| names containing "and" | 35% | **2%** |
| closeness to canonical gold term | 0.766 | **0.886** |
| duplicate names per repeated concept | 2.29 | **1.35** |

"Benefits and Reimbursement" → "Benefits". Fewer words scored *better*, not merely
shorter. A follow-up (`naming_trypart.py`) tested resolving "A and B" compounds by
picking the part closest to the cluster centroid — it **lost** (0.682 vs 0.733) and was
not shipped.

## 8. Robustness vs regex

On a field with a clean regex pattern, regex **silently dropped 519 of 3,167** clauses
(16%) that plainly named a state — case/format brittleness (ALL-CAPS "STATE OF NEW
YORK"). Only 173 (5%) genuinely name no jurisdiction. The embedding method is
surface-robust and makes the genuinely-undefined items visible as their own cluster
instead of returning nothing.

## 9. Negative results

| hypothesis | outcome | script |
|---|---|---|
| Hyperbolic clusters better | **FALSE, 6×** — incl. natively-trained Riemannian: NMI 0.19 vs Euclidean 0.47 | `native_hyperbolic.py` |
| Crystallization feedback refines | **FALSE** — degrades monotonically 0.522 → 0.284 → 0.227 → 0.172 | `crystallize_loop.py` |
| Hyperbolic stores hierarchy at scale | **RETRACTED — was a measurement artifact.** See §11. | `tree_scale_fixed.py` |
| Whitening improves clustering | **FALSE** — 68.9% → 45.4%; top PCA components *are* the signal | `amz_geometry.py` |
| Mean-centering fixes anisotropy free | **TRUE** — cat-pair cosine 0.91 → −0.24, clustering unchanged | `amz_geometry.py` |
| Removing a concept direction disentangles | **WEAK** — needs mean-centering first; effect small | `amz_concept_erase.py` |
| Cluster-first works on incidental attributes | **FALSE** — periodicity 33.9% vs 80.1% majority baseline | `periodicity_extract.py` |
| Annealed refine beats greedy | **FALSE** — −2.7 purity | `compare_variants.py` |
| Compound names resolvable by centroid | **FALSE** — 0.682 vs 0.733 | `naming_trypart.py` |

The hyperbolic clustering result contradicts HypHC (NeurIPS 2020) and gHHC (KDD 2019)
on these corpora. Treat it as a replication failure with a named target, not a
refutation — the comparison did not match their tuning budgets or protocols.

## 10. Known limitations

- The regex ground-truth oracle is itself imperfect (it dropped 16% of resolvable
  clauses). Headline extraction accuracy should be re-confirmed by blind manual
  adjudication.
- LEDGAR clauses are standalone; the contract-level rollup is untested.
- EMERGE has no validated gold-free quality metric — the open problem in §10 of the PRD.
- Cross-domain runs used balanced subsets (2,500–6,000 items), not full corpora.


---

## 11. Correction — the retracted hyperbolic storage claim (2026-08-26)

**What we published:** hyperbolic embeddings store a large hierarchy without collapse,
tree-distance correlation flat at 0.42–0.46 from 20k→600k nodes at dim 8, vs Euclidean
0.14–0.21 (`tree_scale.py`).

**The defect.** Evaluation pairs were sampled uniformly at random
(`pa = rng.integers(0, N, 800)`). In a broad tree, two random nodes almost always meet
only at the root, so the target tree-distance was nearly constant — in one diagnostic,
643 of 800 pairs shared the identical distance (std 0.89). Spearman correlation against
a near-constant target is not meaningful. The same defect first surfaced on the real
Amazon run, where **both** geometries scored ≈0 (−0.018 / −0.033) — a broken
measurement, not a result.

**The fix.** Stratified pair sampling (one partner drawn per ancestor level, spanning
the full distance range) plus a validity gate that refuses to report any correlation
when the target has <4 distinct values or std <0.5.

**Corrected results** (`tree_scale_fixed.py`, `amazon_scale_fixed.py`):

| hierarchy | nodes | Euclidean | hyperbolic |
|---|---|---|---|
| synthetic k-ary (b=5) | 200,000 | **0.588** | 0.318 |
| synthetic k-ary (b=5) | 600,000 | **0.501** | 0.230 |
| real discovered, wide/shallow (8×5) | 234,828 | **0.840** | 0.082 |
| real discovered, narrow/deep (3×11) | 283,792 | **0.832** | 0.067 |

**Ruled out** as alternative explanations: training budget (re-ran at 5× — synthetic
numbers unchanged) and tree shape (tested wide/shallow and narrow/deep on real data —
same verdict).

**Standing conclusion.** Euclidean preserves tree distance better than hyperbolic at
dim 8 on every hierarchy we tested, synthetic and real. Hyperbolic now has **no**
measured advantage anywhere in this project — 7 independent losses. The honest nuance:
under the original far-pairs-only sampling hyperbolic scored higher, so it may preserve
*maximally distant* relations better; preserving the full distance range is the correct
test for storage, and it loses that.

**Scope.** This does not replicate or refute published hyperbolic-embedding results
(e.g. Sala et al. ICML 2018), which use different dimensions, losses and metrics
(Hits@10, depth–radius correlation, MAP). It retracts *our* measurement only.


---

## 12. SECOND CORRECTION — our hyperbolic arm fails its positive control (2026-08-26)

§11 retracted the hyperbolic storage claim and concluded "Euclidean wins everywhere".
**That conclusion is now also withdrawn.** It was produced by a hyperbolic
implementation that does not pass a benchmark with a known answer.

**The control.** WordNet nouns (82,115 synsets, depth 18) are the canonical benchmark
where hyperbolic embeddings are published to win decisively — Nickel & Kiela (NeurIPS
2017) and Sala et al. (ICML 2018, MAP 0.989 in *two* dimensions). Run under our own
protocol, with the transitive closure of the hypernym relation (603,757 edges,
matching the published setup):

| metric | Euclidean | hyperbolic | published expectation |
|---|---|---|---|
| MRR, parent reconstruction (published-style) | **0.756** | 0.391 | hyperbolic ≈0.98 |
| tree-distance Spearman (our metric) | **0.610** | −0.351 | — |

Hyperbolic loses on **both** metrics, including the one the literature uses. Our
hyperbolic number is far below published values while our Euclidean number is
reasonable. The most likely cause is optimizer configuration — RiemannianAdam at
lr=0.05 with no burn-in phase, saturating points against the ball boundary in float32.
Published protocols use burn-in (10 epochs at one-tenth the learning rate) and tuned
Riemannian SGD.

**Standing position on hyperbolic in this repo: NO VERDICT.**
- The original "hyperbolic stores hierarchies without collapse" claim: **withdrawn**
  (degenerate evaluation sampling, §11).
- The replacement "Euclidean wins everywhere" claim: **also withdrawn** (the hyperbolic
  arm fails its positive control).
- We are not asserting that hyperbolic is better *or* worse. We are asserting that
  **our apparatus cannot currently measure it**, and we know this because it fails a
  benchmark with a known answer.

Anyone reproducing hyperbolic comparisons from this repo should fix the optimizer
setup and re-establish the WordNet control **before** trusting any hyperbolic number
here. `wordnet_control.py` and `wordnet_metric_check.py` are the control harness.

**Note on the rest of the repo.** The Euclidean-only results — the cohesion gate, the
extraction frontier, naming, MAP/EMERGE, cross-domain generality — do not depend on the
hyperbolic arm and are unaffected by this correction.


---

## 13. THIRD CORRECTION — hyperbolic works; our OPTIMIZER was the problem (2026-08-27)

§12 said "no verdict — our apparatus cannot measure hyperbolic". We can now measure it,
and **hyperbolic wins**. The fault was never the geometry; it was using gradient descent
at all.

**The pointer.** [Sala et al., ICML 2018](https://proceedings.mlr.press/v80/sala18a/sala18a.pdf)
abandon SGD for hyperbolic embeddings *precisely because* it suffers poor local minima
and severe initialization sensitivity, and instead use a deterministic **combinatorial
construction** (Sarkar's). Our gradient failure reproduced their documented failure mode
exactly: 88.6% of points pinned at the projection ceiling, radius↔depth ρ = 0.025, loss
falling the whole time.

**Sarkar's construction** (`sarkar_construction.py`, no optimization at all): root at the
origin; children placed at even angular intervals at hyperbolic step τ, positioned via
Möbius isometries that carry each parent to the origin and back.

**WordNet nouns, 82,115 synsets, τ=3.0, TWO dimensions:**

| method | dims | radius↔depth | tree-distance ρ |
|---|---|---|---|
| gradient-trained hyperbolic (ours) | 8 | +0.025 | −0.351 |
| gradient-trained Euclidean (ours) | 8 | — | +0.610 |
| **Sarkar-constructed hyperbolic** | **2** | **+0.774** | **+0.864** |

**Hyperbolic in 2 dimensions beats Euclidean in 8** — the dimension-efficiency result the
literature reports, reproduced here once the construction replaces the optimizer.

**τ sweep** (40k subset) shows the expected curve, including the precision wall Sala et al.
flag: τ=0.4 → 0.479, τ=0.8 → 0.557, τ=1.5 → 0.707, **τ=3.0 → 0.880**, τ=5.0 → 0.626
(degrades; 80% of points past r>0.999999, float64 exhausted).

**Standing position on hyperbolic — REVISED AGAIN:**
- Hyperbolic **does** represent hierarchies with far better dimension efficiency, when
  built by combinatorial construction.
- **Gradient-based Poincaré training is unreliable** and was the sole cause of every
  negative hyperbolic result in this repo. Those results measure our optimizer, not the
  geometry, and should not be cited as evidence about hyperbolic embeddings.
- The clustering comparisons (§9, "hyperbolic loses at clustering 6×") used the same
  broken gradient training and are **likewise not evidence about hyperbolic**. They are
  untrustworthy and would need re-running with a constructed embedding.

**Method note for anyone reproducing:** do not gradient-train Poincaré embeddings without
first passing a control where the answer is known. `wordnet_control.py` +
`hyp_diagnose.py` (radius↔depth ρ, boundary-pinning %) are that gate. Loss is *not* a
health signal — ours fell monotonically while the representation carried no hierarchy.

**Scope addendum (owner, 2026-09-01) — the §11 "real discovered" rows have a second,
independent defect.** Those 235k/284k-node hierarchies were imposed by divisive KMeans
on Amazon product embeddings; no one verified the underlying data has intrinsic deep
hierarchy. A storage test on a KMeans-imposed tree measures an artificial hierarchy —
a known input limitation, not evidence about hyperbolic geometry. This argument covers
the "real discovered" rows only: the synthetic k-ary rows were genuinely hierarchical
by construction, so their result is explained by the broken optimizer alone (§12–13).
Any future storage test must first pass the target-distance validity gate (≥4 distinct
values, std ≥0.5) AND establish that the tree reflects real structure, e.g. a
gold-label hierarchy or WordNet, not a clustering artifact.

## Anchors: is a taxonomy in the company's own words measured? (2026-10-25, `anchor_test.py`, `anchor_results.json`)

Pre-registered before the run. LEDGAR's 100 clause-type names stand in for a legal team's playbook terms; 20 drawn at
random (seed 2026); the hidden labels score them. Production path: `embed_names`, `TAU = 0.60`, nearest anchor.

| gate | A: name only | B: name + 5 example clauses (pre-registered after A failed) | pass |
|---|---|---|---|
| A1 median precision | 0.37 FAIL | 0.25 FAIL | >= 0.70 |
| A2 median recall | 0.35 FAIL | 0.81 PASS | >= 0.50 |
| A3 off-domain placebos (10), total | 2 of 60,000 PASS | n/a | < 0.5% |
| A3b legal-sounding placebos (5), max | 0.2% PASS ("crop insurance" took 130 Insurances clauses) | n/a | <= 1% |
| A4 unanchored types still found in discovery | 10 of 14 FAIL | not re-run | >= 90% |
| A5 other-type clauses pulled into anchors | 20.6% FAIL | 65% FAIL | <= 5% |

- Anchors are not a confirmation machine here: fake names attract nothing (unlike the 2026-06-10 Egan experiment).
- Name-only anchors split in two: distinctive names work (Notices 0.98 precision, Change In Control 0.83, Intellectual
  Property 0.82, Liens 0.71); broad names vacuum their neighbours (Amendments took 3,301 clauses, 16% amendments, mostly
  Counterparts; Disclosures swallowed Confidentiality; Payments swallowed Expenses); some attract nothing (Survival 6 of
  1,469, Existence 2). No TAU fixes it: 0.70 gives 0.87 precision at 0.005 recall; 0.50 gives 0.71 recall at 0.11.
- Exemplars lift recall but the leave-one-out threshold is too loose: broad anchors swallow whole neighbourhoods
  (Payments 5,856, Authority 4,744). Distinctive concepts stay good (Arbitration 0.82 / 0.82, IP 0.81 / 0.83,
  Subsidiaries 0.92 precision).
- Caveats: LEDGAR types are heading-derived and overlap (Waivers / No Waivers / Waiver Of Jury Trials), so exact-type
  precision is a lower bound (No Waivers family precision 0.93). A4 is weak: the unanchored baseline itself finds only
  14 of the 80 types at purity >= 50%.
- Standing: "a taxonomy from corporate knowledge" is NOT measured as working for arbitrary playbook terms. It works for
  distinctive concepts and fails for broad or overlapping ones, with up to a fifth of the corpus moved as collateral.
  Not tried (would be a new pre-registration): a per-anchor precision check by a blind judge before an anchor is
  accepted, and competitive assignment that leaves contested clauses in discovery.

### Condition C: blind-judge acceptance gate (2026-10-25, `anchor_judge_test.py`, `anchor_judge_results.json`)

Pre-registered after A and B failed. Name anchors as in A; an anchor is kept only if a blind local judge says yes to
>= 70% of 15 random members ("Is this clause a '<name>' clause? yes/no, unsure = no"). Judge gemma3:12b (amended from
27b before any judgment: the GPU was busy with a holo-splat job and the 27b model timed out).

| gate | result | pass |
|---|---|---|
| C1 median true precision of accepted anchors | 0.37 | >= 0.70 FAIL |
| C2 judge decision agrees with truth | 35% | >= 80% FAIL |
| C3 capturing placebos rejected | 1 of 2 ("patent prosecution" accepted at 0.87) | 2 of 2 FAIL |
| C4 other-type clauses in accepted anchors | 16% | <= 5% FAIL |
| C5 anchors accepted | 18 of 20 | >= 5 PASS |

- The judge is not a rubber stamp: on deliberately wrong pairs (Notices on governing-law clauses, Survival on
  base-salary clauses, 5 pairs x 5 clauses) it said yes 0 of 25 times. It fails on the near cases.
- The failure mode, read off the members: anchors attach to what a clause MENTIONS, not what it DOES. "Amendments"
  captures the governing-law and counterparts clauses of amendment documents ("This Amendment shall be governed by
  ..."); "patent prosecution" captures the counterparts clause of a Patent Security Agreement (and, rightly, real
  patent-filing cooperation clauses: this placebo was not empty-domain). A yes/no question naming one category
  shares the same confusion. Same lesson as 2026-06-10 ("nomic embeds content, not register").
- Standing: anchors as implemented (name or name + exemplars, with or without a yes/no judge) do not give a precise
  taxonomy in the company's own words on LEDGAR. Next hypothesis, not yet run: a forced-choice judge that assigns
  each clause's FUNCTION among all anchors plus "other", instead of a leading yes/no per anchor.

### Condition D: forced-choice function judge (2026-10-25, `anchor_forced_test.py`, `anchor_forced_results.json`)

Pre-registered after C. One change: the judge picks which ONE of the 20 anchors (plus "Other", shuffled) describes
what a sampled clause DOES; an anchor is kept if >= 70% of its 15 sampled members come back to it.

| gate | C (yes/no) | D (forced choice) | pass |
|---|---|---|---|
| C1 median true precision of accepted anchors | 0.37 | 0.44 FAIL | >= 0.70 |
| C2 judge decision agrees with truth | 35% | 55% FAIL | >= 80% |
| C3 capturing placebos rejected | 1 of 2 | 2 of 2 PASS | 2 of 2 |
| C4 other-type clauses in accepted anchors | 16% | 2.3% PASS | <= 5% |
| C5 anchors accepted | 18 | 8 PASS | >= 5 |

- The forced choice fixes safety: both capturing placebos rejected (their members went to Duties, IP, Disclosures),
  collateral down from 16% to 2.3%, the vacuuming anchors rejected (Amendments 0.27, Disclosures 0.27, Payments 0.60,
  Subsidiaries 0.20, Terms 0.47).
- It does not fix selection: it rejects two of the best anchors (Intellectual Property, true 0.82, judged 0.33;
  Change In Control, true 0.83, judged 0.67) and accepts weak ones (Authority, true 0.21, judged 0.80; Duties 0.37).
  The 12B judge over-uses "Duties" (11 of 15 "crop insurance" members). Part of the C1 miss is LEDGAR's overlapping
  types: No Waivers is 0.26 exact but 0.93 by family.
- Line closed, as pre-registered: four conditions (A name, B name + exemplars, C yes/no judge, D forced-choice
  judge), none meets precision. Standing: anchors are safe to SUGGEST vocabulary and to find where a playbook term
  lands (D rejects fakes and keeps collateral at 2%), but they do not yet give a precise taxonomy in the company's
  own words. Untested knob, recorded not run: a stronger judge (27B or frontier) with a larger sample per anchor.

### Condition E: anchor plus human picks (2026-10-25, `anchor_feedback_test.py`, `anchor_feedback_results.json`)

Owner's correction after D: the anchor is not meant to work alone; once set, the human picks which clauses match it
in the company's sense. Pre-registered: simulated human (yes iff exact hidden type), 10 candidates per round (first
round by name similarity, later rounds by a logistic regression on the ticks), clause joins its best anchor at
p >= 0.5. Same 20 random anchors.

| picks per anchor | precision (median) | recall (median) | collateral | random-candidate control: recall |
|---|---|---|---|---|
| 10 | 0.49 | 0.27 | 3.8% | 0.00 (16 of 20 anchors never see a positive) |
| **20 (gated)** | **0.54 FAIL** | **0.37 FAIL** | **3.4% PASS** | 0.00 |
| 40 | 0.57 | 0.51 | 4.3% | 0.00 |

F4 placebos end empty: PASS (2 of 2). Against the machine alone (A: 0.37 / 0.35 / 21%), every measure improves.

- The anchor name is what makes the picks count: with random candidates, the same budget almost never shows the
  human a single positive (recall 0 at every budget).
- At 20 picks, 9 of 20 anchors reach precision >= 0.70 (Notices 0.99, Disclosures 0.96, Terms 0.94, Survival 0.92,
  Subsidiaries 0.85, Change In Control 0.83, IP 0.82, Arbitration 0.78, Liens 0.70); IP, Arbitration, Notices and
  Subsidiaries also reach recall >= 0.50.
- Failures are rare types (Books 23 clauses, Qualifications 47, Existence 258) and overlapping types (No Waivers vs
  Waivers, Duties vs Positions). The simulated human is strict (exact type); a real team that treats Waivers and No
  Waivers as one concept would score higher, so this is a lower bound for overlapping vocabularies.
- Standing: "set an anchor, then pick what matches it in your company's sense" is the right design and is safe
  (collateral under 5%, fakes stay empty), but 20 picks per concept do not reach the pre-registered precision and
  recall; 40 picks reach the recall bar, not the precision bar. Not yet tested: smarter candidate choice (show the
  most uncertain clauses, not only the top-rated), and a real person instead of the label oracle.

### Condition E scored by validity, not label agreement (2026-10-25, `anchor_validity.py`, `anchor_validity_results.json`)

Owner: "the question must not be if it found the same exact as the gold, but if it found valid ones." Pre-registered
before judging: condition E at 20 picks; per anchor up to 8 disputed members (assigned, label differs), 2 label-matching
members and 2 random clauses of unrelated types, 233 items shuffled and blind; two frontier-model judges (Claude
subagents, half each) asked whether a legal team filing under the anchor would accept the clause there, by function,
unclear = invalid; they were told not to open the key.

| gate | result | pass |
|---|---|---|
| V0 judge trust: accepts label matches / rejects random | 94.9% / 95.0% | both >= 90% PASS |
| V1 median validity precision | **0.92** (label precision 0.54) | >= 0.70 PASS |

- 16 of 20 anchors reach >= 0.70 validity precision; No Waivers 0.34 by label is 1.00 valid (its "wrong" members are
  Waivers clauses), Positions 0.25 -> 0.81, Definitions 0.44 -> 0.86, Authority 0.55 -> 0.83.
- Still weak: Qualifications 0.41, Amendments 0.50 (4 members), Books 0.59, Duties 0.62.
- Limits: 8 disputed items per anchor (each rate is +-~17 points); calibration negatives are easy (random unrelated
  types), so the judge's leniency on near misses is not calibrated; the judges are the same model family as the
  experimenter; recall is still measured against labels (0.37 median), and how many valid clauses each anchor missed
  is unknown.
- Standing: with an anchor plus 20 human picks per concept, about 9 in 10 of the clauses Nomen files under a
  company's term are valid uses of that term (median, 16/20 concepts above 70%). The label-agreement scores of
  conditions A-E understate validity because LEDGAR gives each clause one heading-derived type.

## Anchor validity v2: pre-registered out-of-sample replication (2026-10-25, `docs/PREREG_anchor_validity_v2.md`, `anchor_validity_v2.py`, `anchor_validity_v2_results.json`)

Protocol committed before any data (1abd6d8, deviations log f94bad0). 20 anchors drawn at random from the 80 types
not used in v1; treatment E = anchor + 20 simulated human picks; baseline A = anchor name only; 842 blind shuffled
items, every item judged by two independent judges (J1 Claude Opus, J2 Claude Sonnet); primary verdict = both valid.

| hypothesis | measure | result | verdict |
|---|---|---|---|
| H3 judges reliable | J1 accepts gold / rejects random; J2 same; kappa | 94.7% / 100%; 96.5% / 95.0%; 0.757 | PASS |
| H1 E is valid | median validity precision, bootstrap 95% CI | **0.989 [0.914, 1.000]** (label precision 0.608) | PASS |
| H2 human picks matter | E vs A, Wilcoxon one-sided, 17 paired anchors | E 0.989 vs A 0.735, p = 0.002 | PASS |
| H4 E finds most valid clauses | median validity recall | 0.419 | FAIL |

Diagnostics: hard decoys (the nearest other clause type shown under the anchor) accepted by J1 15%, J2 28% (both:
at most 15%), so the judges are somewhat lenient on near misses; far-band non-members judged valid 0% / 7.5%.

- Where name-only anchors fail and picks rescue them: Litigations A 0.07 -> E 0.99, Enforceability 0.16 -> 0.96,
  Capitalization 0.17 -> 0.99, Releases 0.27 -> 0.77.
- Failures: Miscellaneous 0.14 (no coherent function), Construction 0.47 (29 members), Assigns (E produced no
  members: no model fit a positive above 0.5).
- Limitation found by reading members: "Titles" scores 1.00 valid but every disputed member is a Headings clause
  ("headings are for convenience only"); LEDGAR's Titles means title to property, which the simulated human ticked.
  The model drifted to the other sense of the word and the judges, who see only the name, accepted it. Validity by
  name cannot see a drift to another legitimate sense. Scoring Titles at its label precision (0.05) leaves the median
  at 0.98.
- Standing (replicated out of sample): with a company term plus about 20 human picks, the clauses Nomen files under
  the term are valid uses of it at a median of about 99% (95% CI lower bound 91%), significantly better than the
  term alone (74%). It finds about 42% of the valid clauses (median); recall, not precision, is the open problem.
  Not tested: a real person instead of the label oracle; uncertainty sampling for recall; other corpora.

## v3: anchor + picks at zero LLM calls vs an LLM reading every clause (2026-10-26, `docs/PREREG_anchor_cost_v3.md`, `anchor_cost_v3.py`, `anchor_cost_v3_results.json`)

Pre-registered (9f65eb6) before any data; Nomen predictions (e5e1aff) and LLM outputs and pool (b7cc5fc) committed
before any judgment. Held-out random test set of 2,000 clauses, the 20 v2 terms; LLM baseline = Claude Sonnet, one
call per clause; 785 blind pooled pairs judged by two Opus judges; valid = both.

| hypothesis | result | verdict |
|---|---|---|
| H7 judges reliable | J1 accepts 90.0% of label positives, rejects 100% of negatives; J2 87.5% / 97.5%; kappa 0.81 | FAIL (J2 accepted 35 of 40 positives; 36 needed) |
| H5 Nomen precision not worse at 0 calls | (would pass: R20 - LLM = +9.6 points, 95% CI [+5.8, +13.5]) | NOT ESTABLISHED (H7) |
| H6 some budget <= 80 picks matches LLM recall | (would fail: best is U80, recall 0.631 vs 0.928, difference -29.7 points, CI [-33.9, -25.5]) | NOT ESTABLISHED (H7) |

| system | LLM calls / 60k | human picks | validity precision | pooled validity recall |
|---|---|---|---|---|
| Nomen R20 | 0 | 400 | 0.936 | 0.474 |
| Nomen R40 | 0 | 800 | 0.939 | 0.528 |
| Nomen R80 | 0 | 1,600 | 0.900 | 0.517 |
| Nomen U40 (least sure first) | 0 | 800 | 0.911 | 0.607 |
| Nomen U80 (least sure first) | 0 | 1,600 | 0.914 | 0.631 |
| LLM reads every clause | 60,000 | 0 | 0.840 | 0.928 |

- Formally, by the protocol, nothing is established: one judge fell 2.5 points under the calibration bar on
  label positives (some LEDGAR heading labels are themselves debatable, e.g. Titles). The descriptive picture is not
  close on either measure: Nomen is more precise than the LLM at zero calls (CI of the difference entirely above 0),
  and far below it on recall at every budget tested.
- "Least sure first" works as intended: recall 0.607 at 40 picks vs 0.528 ranked, at similar precision.
- Standing: "cheaper at the same quality" is NOT supported for full coverage. What the data show: Nomen files
  about half to two thirds of each concept's valid clauses, more precisely than an LLM, at zero LLM calls; the LLM
  finds about 93% at one call per clause. Untested successor: a cascade where Nomen files its confident clauses at
  zero calls and the LLM reads only the rest.
- Limits: pooled recall assumes unproposed pairs are invalid; judges and baseline are both Claude models; simulated
  human = label oracle.

## Catalog retrieval with a hyperbolic index over rules, decisions and skills (2026-11-25, `docs/catalog_retrieval/design.md`, `experiments/catalog_retrieval/`)

### Preregistration (before any test-split run)

- Study `catalog-retrieval-hyperbolic-01` , exploratory, study record schema
  `ngc-eval/study-record/v1`.
- Question: does a hyperbolic hierarchical index of rules, decisions and skills put the gold item of a real agent
  task in its top 10 more often than flat bge-m3 cosine?
- Design: `docs/catalog_retrieval/design.md` with amendment v2 (sha256 `7c99d0dc...`) at commit `008909a`. Design
  hash `af01e79944ea...`. Reviews: v1 FIX-FIRST (13 findings), v2 MERGE (2 MEDIUM and 7 LOW findings that bind the
  wording of this report).
- Record: `<data>/catalog_retrieval/study/record.json`, sha256
  `a63882d6fddba1bf13ab0c7ef66098233e43140a7ced110dcda1e3a8c420d01a`, registered in `ngc.record_register` as seq 518
  at 2026-11-25 21:02:06 -05:00, before any test-split output existed. The registration proves that the design
  existed before scoring, not before the data: the unit counts are self-reported.
- Answer key v3: `tasks.jsonl` sha256 `71f49d73...` (424 tasks; test 309 tasks in 144 sessions), persisted as
  `ngc.gold_dataset` `catalog-retrieval-work2283-v3`. The task texts and the catalog are private and are not in this
  repository.
- Primary outcome: hit@10 of the first gold item on 144 test sessions (one task per session). H1 to H4: hyp_tree
  minus flat, bm25, llm_catalog and popularity > 0. Secondary: H5 (minus tree_cos), H6 (flat_pca minus flat < 0),
  H7 (minus flat_pca).
- Frozen configuration (dev only): dim 256, ball_dim 256, tau 1.5, beam 24, one landing node; BM25 k1 2.5, b 0.75.
- The only verdict word is the descriptive reading of `score.py reading()`: POSITIVE, NEGATIVE or INCONCLUSIVE.
- Hierarchy gate (preregistered in `docs/catalog_retrieval/hierarchy_gate.md`): FAIL before this run, so hyp_tree is
  evidence about an imposed hierarchy only.

### Result (test split run once, 2026-11-26 02:02 to 02:08 UTC; scored once, `ngc.record_register` seq 519)

**Call (the preregistered descriptive reading): NEGATIVE. Action: keep the simpler method; do not build this index.**
The CHEAPER flag is false. H1 to H7 are `estimate_only` (exploratory study, no gate PASS or FAIL).

Primary outcome, hit@10 of the first gold item on the 144 test sessions (Wilson 95%), and the same on all 309 test
tasks (session-cluster bootstrap 95%, secondary):

| arm | role | hits / 144 | hit@10, units | hit@10, all tasks | MRR, all tasks | recall@10, all tasks |
|---|---|---|---|---|---|---|
| flat_pca (256-d) | secondary | 95 | 0.660 [0.579, 0.732] | 0.706 [0.634, 0.768] | 0.517 | 0.675 |
| flat (1024-d) | baseline | 92 | 0.639 [0.558, 0.713] | 0.699 [0.625, 0.767] | 0.515 | 0.667 |
| bm25 | control | 92 | 0.639 [0.558, 0.713] | 0.683 [0.602, 0.754] | 0.536 | 0.661 |
| llm_catalog | control | 60 | 0.417 [0.339, 0.498] | 0.466 [0.399, 0.532] | 0.289 | 0.461 |
| tree_cos | secondary | 58 | 0.403 [0.326, 0.484] | 0.440 [0.373, 0.507] | 0.339 | 0.433 |
| hyp_tree | treatment | 56 | 0.389 [0.313, 0.470] | 0.408 [0.344, 0.476] | 0.327 | 0.406 |
| popularity | control | 3 | 0.021 [0.007, 0.059] | 0.010 [0.000, 0.025] | 0.006 | 0.013 |
| random | secondary | 3 | 0.021 [0.007, 0.059] | 0.013 [0.003, 0.027] | 0.007 | 0.012 |

Paired hit@10 differences that the reading rule reads (hyp_tree minus the arm, bootstrap 95%):

| minus | 144 units | 309 tasks |
|---|---|---|
| bm25 (BEST_SIMPLE, fixed on dev) | -0.250 [-0.333, -0.167] | -0.275 [-0.332, -0.207] |
| flat | -0.250 [-0.340, -0.167] | -0.291 [-0.354, -0.216] |
| llm_catalog | -0.028 [-0.139, 0.083] | -0.058 [-0.125, 0.012] |

Per task type on the units, hyp_tree minus bm25: skill_call (25 units) -0.120, security_review (64) -0.391,
decision_brief (55) -0.145. No type has a positive estimate, both upper bounds against bm25 are below 0, so the
rule gives NEGATIVE. hyp_tree minus llm_catalog by type: skill_call -0.360, security_review -0.016,
decision_brief +0.109 (interval [-0.091, 0.309]).

Hypotheses (unit counts, Newcombe 95%, from `score-record`):

| id | contrast | estimate | reading |
|---|---|---|---|
| H1 | hyp_tree minus flat | -0.250 [-0.356, -0.135] | the predicted gain is contradicted |
| H2 | hyp_tree minus bm25 | -0.250 [-0.356, -0.135] | the predicted gain is contradicted |
| H3 | hyp_tree minus llm_catalog | -0.028 [-0.139, 0.085] | no difference shown |
| H4 | hyp_tree minus popularity | +0.368 [0.283, 0.451] | hyp_tree is above the popularity control |
| H5 | hyp_tree minus tree_cos | -0.014 [-0.125, 0.098] | no gain from the ball ranking over hops with cosine ties |
| H6 | flat_pca minus flat | +0.021 [-0.089, 0.130] | the predicted loss from 1024 to 256 dimensions does not appear |
| H7 | hyp_tree minus flat_pca | -0.271 [-0.376, -0.156] | the tree commit loses against cosine in the same space |

What the result means, in the words the second review requires:

- hyp_tree is, in its top ranks, a commit to one of 88 leaf clusters of an imposed tree. On dev, 8.9 of its 10 top
  items came from the landing cluster and the gold item was in that cluster in 46 of 115 tasks. The loss is the cost
  of this commit: tree_cos minus flat_pca on the units is -0.257 [-0.362, -0.142], and flat_pca in the same 256-d
  space has no loss against flat.
- H5 compares two ranking rules (distance in the ball against hops with cosine ties). It does not isolate the
  curvature. On dev a Euclidean copy of the construction gave the same hits (48 against 49). On all test tasks
  hyp_tree minus tree_cos is -0.032 [-0.048, -0.017] on hit@10 and -0.012 [-0.025, 0.002] on MRR. The study gives
  no evidence for or against the hyperbolic metric itself.
- The hierarchy gate failed on coverage: real edges reach 230 of 987 items (0.23, bar 0.50) in 68 small
  components, too few for a real-edge tree. The tree-likeness test was uninformative: the largest component (31
  nodes) has delta 0.0, the floor, and so have 8 of the 20 shuffles (the design text says 9: erratum). So the result
  is about an imposed hierarchy only.
- Gui's parent-disambiguation arm is UNTESTED, not falsified: no item has two or more real parents of one kind
  (0 of 214 skill headers declare a Rule F folder). Type discovery ran on dev only, with the v1 descent, and gave one
  candidate type that passed its blind judge; it is a proposal, not a result of this test.
- skill_call (44 tasks, 25 units) is the nearest proxy for "the agent needs X and does not know it". There
  llm_catalog 0.477 and flat 0.409 lead, bm25 has 0.250, and hyp_tree has 0.068 (3 of 44). The intervals are wide.
- Cost: every arm but llm_catalog costs 0 USD. llm_catalog cost 1.59 USD per 1000 queries (0.489 USD for 309
  calls) at a median of 1.9 s. Ranking latency: bm25 13.0 ms, flat 0.2 ms, flat_pca 0.7 ms, hyp_tree 1.8 ms. Every
  embedding arm also pays the bge-m3 query embedding (about 0.34 s, GPU); BM25 pays none. hyp_tree cannot be cheaper
  than bm25, and the CHEAPER flag (against llm_catalog only) is false: non-inferiority within 0.05 is not shown.
- Scope: one training-free construction, one corpus of 987 items, one owner, labels from citations and skill calls.
  The study does not test a trained hyperbolic embedding, a real-edge hierarchy or a larger catalog.

Deviations and limits of the run:

- Commit: the test ran at `b8ca8ad`, which adds only the preregistration entry above to `008909a`; the diff of
  `experiments/` and `tests/` between the two commits is empty. The tree was clean.
- Embedder check before the test embedding: smallest cosine to the item cache 0.99999 (bar 0.9999); digest
  `79076464...`.
- llm_catalog: 2 failed rows of 309 (0 valid picks; both are units, 1.4%, below the 10% limit). 4 more replies were
  not a JSON list of numbers (the model tried to do the task); the parser kept digits from them as picks, and all 4
  are misses. Failed rows count as misses of llm_catalog, which favours hyp_tree in H3.
- Gold-fragment stratum (54 tasks with a fragment before masking, 255 without): the order of the arms is the same
  in both; hyp_tree minus bm25 is -0.370 with and -0.255 without.
- Residual cues in key v3 found by the second review: the slug base of the gold inside a longer token in 6 test
  tasks; the ISO date of the gold in 107 test tasks (the item texts do not hold it). For 30 of the 144 units the
  citation of the gold is after the 2000-character cut, which adds label noise for every arm.
- The popularity arm counts dev gold, so its dev pilot value (0.209) was in-sample; on test it has 3 hits.
- The Question in the design keeps v1 words (Poincare disk, rings); treatment v2 uses a ball and one distance.
- Type discovery was not run again at the frozen configuration (no GPU room for the judge model).

Evidence: `<data>/catalog_retrieval/results/test/summary.json` (sha256 `a0cae8ae...`), the arm rows
`arms_b0.75_ball_dim256_beam24_dim256_k12.5_land_all0_tau1.5.jsonl` and `llm_catalog_v3.jsonl`, the unit counts
`study/results.json` (sha256 `65eeafda...`), `study/atlas_seed.json`, the reviews `study/design_review_v1.md` and
`study/design_review_v2.md`, MLflow experiment `work-2283-catalog-retrieval` (8 test runs).

Plain summary: on real agent tasks, the hyperbolic tree index found the right rule, decision or skill in its top 10
for 39% of sessions. Plain embedding search and keyword search (BM25) both found it for 64%. The index loses
because it bets on one small cluster of an invented hierarchy, and this catalog has too few real links to give it
a real one. The result does not say that hyperbolic distance is bad; it says that this index does not pay here.
The idea of choosing between several real parents could not be tested, because no item has several real parents
yet.
