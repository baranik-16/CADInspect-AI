# Adaptive verification

The LangGraph supervisor starts from the structural result and its optional trusted shadow classifier. It assesses eligible regions, plans an action, executes it, verifies the observation, and replans within the per-image budget. Scale instability can increase priority. DINO target comparisons can acquire present peer evidence and request a SAM candidate for unresolved regions. Initialization failure disables that tool for the job. A transient inference error can be retried once and consumes another budget unit.

```powershell
python -m pip install -r requirements-agent.txt
python -m pytest -q
$Dataset = '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip'
$Model = '.\outputs\phase4_ml\logistic.joblib'
python -m backend.inspection.cli $Dataset --agent --agent-model $Model --vision off --out '.\outputs\inspection_agent_cpu'
python -m backend.inspection.cli $Dataset --agent --agent-model $Model --vision dino-sam --device cuda --offline --agent-budget 12 --out '.\outputs\inspection_agent_hybrid'
```

Use the Python runtime for equivalent routing diagnostics. Every image trace records actions, outcome, latency, remaining budget, transitions and review IDs. Review leaves the original decision auditable. Neural segmentation is an unverified image-space candidate.

See the [Version 2 progress record](v2-progress.md) for the paired five-photo comparison.
