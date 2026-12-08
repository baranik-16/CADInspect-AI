# Inspection Copilot

The read-only API retrieves structured inspection facts from the selected run and image in SQLite. For document questions, the local index combines TF-IDF, domain vocabulary and latent semantic retrieval using the installed scikit-learn package. The document index is rebuilt at startup.

## API and local model

GET /api/copilot/status reports index information and local model readiness. POST /api/copilot/ask accepts question, optional run_id, image_id, component_id, compare_run_id, and mode offline or local. Pass the previous response's context for a scoped follow-up. An explicit run or image change clears inherited component scope. Responses carry the answer, evidence sources, warnings, retrieval route, mode and effective context. Structured references can include relative API URLs for the report, image, component, trace or geometry.

Offline retrieval works without a model service. To enable the optional local path, run Ollama and set CADINSPECT_OLLAMA_MODEL to qwen2.5:3b in the shell that starts FastAPI. The client checks the loopback catalog for a local model and calls the loopback chat endpoint with redirects and proxies disabled.

Ollama receives the document question and selected text passages. It returns a bounded JSON list of passage and sentence IDs. The backend validates the references and assembles exact cited sentences. A failed, empty or invalid selection uses the offline retrieval results. Structured reports, operator notes and images stay on the deterministic SQLite path.

Component decisions, reasons and human review dispositions are separate evidence. Position and size are provisional image-space values. The client decides whether to retain conversation context. See the [progress record](v2-progress.md) for live validation.
