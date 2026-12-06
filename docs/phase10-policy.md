# Offline inspection-policy research

The live supervisor is unchanged. This experiment replays recorded Phase 4 synthetic binary evidence; it does not execute real tools, learn from human review, or certify production decisions. It uses tabular Q-learning with a finite horizon and asymmetric terminal reward. Classical mode reveals a subset of recorded classical features then the remaining features. Hybrid mode starts with all seven classical features, then reveals DINOv2 features, then SAM features. The order is fixed; the learned policy decides whether to continue or stop with PRESENT, MISSING or REVIEW. Acquisition costs (0.10, 0.18 reward units) are design assumptions, not seconds or measured GPU cost. Initial evidence is free in the simulator. No new dependencies.

## Evaluation

An outer leave-one-assembly-out split holds all transformations of every held-out assembly out of training. For policy training, stage-specific logistic regression scores are produced by inner leave-one-source-out cross-fitting within the outer training partition. The classifiers are then refit on the outer training partition for held-out inference. The policy uses stage and discretised uncalibrated score only, never source ID, defect type, or label as state. Labels are used for rewards and evaluation. The policy is trained for 6,000 episodes with seeded epsilon-greedy exploration and a decreasing learning rate. Episodes replay finite recorded samples, not independent new observations. Unseen states abstain. Correct decision +1, false missing -1, false present -3, review -0.25. These values are illustrative, not factory economics.

Run from project root:

```powershell
python -m research.phase10 .\outputs\phase4_synthetic\features.csv --mode classical --out .\outputs\phase10_classical
python -m research.phase10 .\outputs\phase4_synthetic_hybrid\features.csv --mode hybrid --out .\outputs\phase10_hybrid
```

Required features must be complete and finite for eligible binary rows; missing neural data is rejected rather than fabricated. The geometry/review transforms without binary labels are excluded. Outputs: metrics.csv, predictions.csv and policy.json. Compare cheap (stage 0 threshold .5), exhaustive (all available stages threshold .5), heuristic (stop outside .2-.8; review if still borderline at last stage), and Q-learning. Missing F1 treats review as no positive detection, while false_present separately counts escaped missing predictions and coverage measures decisive fraction. Decisive accuracy is undefined if everything is reviewed. A lower cost or fewer escaped misses can come from excessive abstention; inspect coverage, F1 and reward together. Do not tune costs or thresholds on these held-out outcomes and then claim independent validation. Only two assemblies, provisional source labels and synthetic crops severely limit generalisation. The current policy cannot choose SAM before DINO, independently verify identity, or replace the production LangGraph supervisor. No live latency improvements are claimed.
