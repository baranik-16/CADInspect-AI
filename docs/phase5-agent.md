# Adaptive verification

The supervisor runs after classical inspection. It scores eligible fasteners with the locally trained classical Phase 4 model (optional), queues disagreements first, then inspectable uncertain parts, missing/anomalous parts and borderline scores. The graph has assess, execute and finish nodes. Each execution consumes one budget unit, including failed attempts. DINO evidence is collected for selected targets and comparable peers; SAM is requested for unresolved targets after DINO succeeds. The multiscale tool measures edge support at native and interpolated 2x resolution; it cannot recover missing optical information and is diagnostic only.

```powershell
python -m pip install -r requirements-agent.txt
python -m pytest -q
$Dataset = '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip'
$Model = '.\outputs\phase4_ml\logistic.joblib'
python -m backend.inspection.cli $Dataset --agent --agent-model $Model --vision off --out '.\outputs\inspection_agent_cpu'
python -m backend.inspection.cli $Dataset --agent --agent-model $Model --vision dino-sam --device cuda --offline --agent-budget 12 --out '.\outputs\inspection_agent_hybrid'
```

Use `--agent-runtime python` only for explicit diagnostic fallback; default is LangGraph. Do not combine `--agent` with `--fusion`. Budget is per image, not a wall-clock limit. Model initialization and classical inspection are outside the budget. Load only trusted local joblib artifacts. The default LangGraph runtime requires local verification; this environment could not install LangGraph or run pretrained models. Python routing, classical/ML dataset execution and simulated neural tool tests were executed here.

Outputs include agent_trace.json per image, agent metadata in summary.json, structured per-component agent evidence in inspection.json and flattened columns in components.csv. Existing baseline decisions remain auditable. ML disagreement requests review rather than making a new missing or present claim. Provisional uncertain-to-present fusion is blocked. Not-visible and quality-rejected parts are not routed to visual tools. SAM proposals do not verify identity. The workflow uses a deterministic queue with conditional SAM scheduling, not an LLM planner, learned tool policy, or global displaced-object search. No independent ground-truth accuracy or runtime improvement is claimed. A missing baseline that conflicts with ML is retained in the audit and becomes uncertain/review, not a pass. Review is required for unresolved evidence.
