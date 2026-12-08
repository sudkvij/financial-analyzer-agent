# Financial Health Analyzer

Multi-agent (LlamaIndex `AgentWorkflow`) analysis of a company's profitability
and liquidity ratios:

```
FundamentalAgent -> ProfitabilityAgent -> LiquidityAgent -> SupervisorAgent [-> EvaluatorAgent]
```

## Layout

```
src/financial_analyzer/
  config.py         settings from env / .env (pydantic-settings), fail-fast
  thresholds.py     scoring thresholds + prompt formatter
  validation.py     ticker validation (runs before any prompt or API call)
  tools.py          agent tools; FMP fetch off the event loop with retries
  agents.py         build_agents(settings): agents built per run
  evaluator.py      evaluator-optimizer loop (ENABLE_EVALUATOR=true)
  pipeline.py       run_analysis(ticker) -> AnalysisResult, with timeout
  batch.py          bounded-concurrency multi-ticker runs
  jobs.py           job store (in-memory; swap for Redis/Firestore to scale out)
  api.py            FastAPI service
  cli.py            command line
```

## Local development

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
copy .env.example .env   # then fill in the keys
.venv\Scripts\financial-analyzer analyze AAPL
.venv\Scripts\financial-analyzer batch AAPL MSFT JPM
.venv\Scripts\uvicorn financial_analyzer.api:app --reload
```

## API

```powershell
curl -X POST localhost:8000/analyses -H "X-API-Key: <key>" -H "Content-Type: application/json" -d '{"ticker":"AAPL"}'
curl localhost:8000/analyses/<job_id> -H "X-API-Key: <key>"
```

Job status: `queued` -> `running` -> `succeeded` (with `result.report`) or `failed` (with `error`).

## Dependencies

`pyproject.toml` lists direct dependencies; `requirements.lock` pins the full
tree for the Linux container. Regenerate after changing dependencies:

```powershell
uv pip compile pyproject.toml --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o requirements.lock
```

## Container

```powershell
docker build -t financial-analyzer .
docker run --rm -p 8080:8080 --env-file .env financial-analyzer
```

## Deployment notes

- **Secrets**: inject `OPENAI_API_KEY`, `FINANCIAL_MODELING_PREP_API_KEY`, `API_KEYS`
  from the platform secret manager. Set `ENVIRONMENT=prod` (this requires `API_KEYS`).
- **Single instance**: jobs are held in memory, so run **max 1 instance** until
  `jobs.py` is backed by a shared store.
- **Background work needs CPU**: analyses keep running after `POST /analyses`
  returns. On Cloud Run, deploy with `--no-cpu-throttling` (CPU always allocated)
  and `--min-instances 1`, `--max-instances 1`, `--timeout 300`.
- `MAX_CONCURRENCY` caps simultaneous analyses per instance (OpenAI/FMP rate limits).

This tool produces informational output only; it is not investment advice.
