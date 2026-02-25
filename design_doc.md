# Design Document — EV Fleet Revenue Prediction & Chat Analytics

ML pipeline for next-day revenue prediction per vehicle, a GenAI chat assistant for fleet analytics, and production-readiness considerations for both systems.

---

## Part A — ML Pipeline

### Objective

Predict next-day revenue for each vehicle in a 50-vehicle EV fleet using telemetry data (speed, SOC, temperature, GPS) and historical revenue records.

### Pipeline

Raw CSVs (16,800 telemetry rows, 700 revenue rows) are cleaned (deduplication, missing-value handling, outlier flagging), then aggregated from hourly to daily granularity. Feature engineering produces ~28 candidate features across speed, SOC, temperature, trip/distance, and temporal categories. A 5-feature subset is selected for modelling to avoid overfitting on the small training set (~450 samples):

| Feature | Description |
|---|---|
| `prev_day_revenue` | Previous day's actual revenue (shifted by 1 day) |
| `expanding_mean_revenue` | Cumulative mean of all prior days' revenue per vehicle |
| `total_distance_km` | Daily distance from Haversine on GPS points |
| `soc_std` | Intra-day battery SOC variability |
| `temp_mean` | Mean ambient temperature |

### Models

Three models representing different ML paradigms are trained and compared:

1. **Ridge Regression** (L2 regularized, alpha=10) — Best linear model for this problem. L2 regularization shrinks coefficients smoothly without eliminating any, which is ideal when all 5 features were pre-selected for importance. Handles correlated features (e.g., `prev_day_revenue` and `expanding_mean_revenue`) more stably than L1. Uses StandardScaler.
2. **Random Forest** (200 trees, max_depth=4, min_samples_leaf=10) — Captures nonlinear relationships by averaging many decorrelated decision trees. Heavy regularization prevents overfitting on the small dataset. Provides feature importance for interpretability.
3. **XGBoost** (100 rounds, max_depth=3, learning_rate=0.05, reg_alpha=5, reg_lambda=10) — Builds trees sequentially, with each tree correcting the errors of previous trees. Strong built-in L1+L2 regularization and shallow trees prevent overfitting. Also provides feature importance.

### Evaluation & Splitting

A strict temporal split is used: January 2–11 for training, January 12–13 for testing. Cross-validation uses `TimeSeriesSplit(n_splits=3)` to respect time ordering. Primary metric is MAE (same units as revenue); RMSE, MAPE, and R² are also reported.

### Data Leakage Prevention

All lag features use `.shift(1)` so only past data is accessed. Expanding mean uses `.shift(1).expanding()`. The scaler is fit on training data only. No random shuffling — train and test sets are separated by date.

### Key Insight

Telemetry features have near-zero correlation with revenue (r ≈ 0.1), making the dataset inherently noisy. This means heavy regularization (Ridge alpha=10, RF max_depth=4, XGBoost reg_lambda=10) outperforms complex models, and the strongest predictors are revenue-history features rather than telemetry signals.

---

## Part B — GenAI Chat Assistant

### Architecture

A LangChain SQL Agent backed by an in-memory SQLite database. The user asks a natural-language question, the agent generates a SQL query against `telemetry` and `revenue` tables, executes it, and returns a formatted answer. Both tables are indexed on `vehicle_id`, `date`, and `(vehicle_id, date)` for query performance.

### LLM Selection

Two providers are supported via a factory pattern (`create_llm`): **GPT-4o-mini** (default, OpenAI) and **Claude Haiku** (alternative, Anthropic). Both run at `temperature=0.0` for deterministic output. A `FakeListChatModel` is available for testing without API keys.

### Guardrails

**Input layer:** Rejects empty input, enforces a 500-character limit, and blocks 10 prompt-injection patterns (e.g., `ignore previous instructions`, `system prompt`, `pretend you are`, `act as`, `override your`). All patterns are compiled with `re.IGNORECASE`.

**Output layer:** Rejects empty or excessively long (>10,000 char) responses. Extracts INR values via regex and flags a warning if any single value exceeds ₹5 crore (50,000,000), catching potential hallucinated figures.

### Why Not RAG

The data is fully structured (two SQL tables with well-defined schemas). SQL queries over structured data produce exact, auditable answers. Embedding-based retrieval would add latency and lose the precision that SQL provides.

### Hallucination Prevention

The agent is grounded by a 64-line system prompt containing table schemas, column descriptions, query guidelines (LIMIT 50, 2 decimal places, INR currency), analytical hints (battery drain calculation, idle detection, speed-revenue correlation), and explicit DML prohibition (no INSERT, UPDATE, DELETE, DROP).

---

## Part C — Production Readiness

### C.1 Model Monitoring & Drift Detection

**Prediction quality monitoring.** The revenue model predicts next-day values, so actuals become available within 24 hours. Each day, compute the MAE between yesterday's predictions and actual revenue. Maintain a 7-day rolling MAE and compare it against a 30-day baseline MAE. If the rolling MAE exceeds the baseline by more than 15%, trigger an alert to the data science team and initiate an automated retraining job.

**Feature drift detection.** Compute the Population Stability Index (PSI) for each of the 5 input features (`prev_day_revenue`, `expanding_mean_revenue`, `total_distance_km`, `soc_std`, `temp_mean`) on a weekly basis, comparing the current week's distribution against the training distribution. Alert when any feature's PSI exceeds 0.2 (indicating a significant distributional shift). Common causes in this domain include fleet expansion with different vehicle types, seasonal temperature shifts affecting `temp_mean`, or route changes affecting `total_distance_km`.

**Automated retraining.** When a MAE alert fires, retrain the full model suite (Ridge, RF, XGBoost) on a 90-day sliding window of the most recent data. Use the same `TimeSeriesSplit` cross-validation to select the best model. Promote the retrained model only if its CV MAE is lower than the current production model's recent performance. Version all trained models and their associated scalers in a model registry (e.g., MLflow) so that any deployment can be rolled back to a previous version.

### C.2 LLM Monitoring Strategy

**Request-level logging.** Log every chat query through LangSmith (LangChain's native tracing platform). Each trace captures: the user's natural-language input, the generated SQL query, the SQL result, the final response, token counts (prompt + completion), end-to-end latency, and whether guardrails were triggered. Store traces for 90 days for audit and debugging.

**Operational metrics.** Track the following on a daily dashboard:
- **p50 and p95 latency** — alert if p95 exceeds 3 seconds (degraded user experience).
- **Daily token cost** — alert if cost exceeds 150% of the 7-day rolling average (protects against runaway loops or abuse).
- **SQL execution success rate** — alert if failure rate exceeds 10% (indicates prompt degradation or schema drift).
- **Guardrail trigger rate** — review blocked queries weekly. A spike in input-guardrail blocks may indicate an attack; a spike in output-guardrail flags may indicate model degradation.

**Quality sampling.** Randomly sample 5% of daily queries for human review. Evaluate whether the SQL query is correct and whether the natural-language answer faithfully represents the SQL result. Feed corrections back into the system prompt as additional examples.

### C.3 A/B Testing Strategy

**Shadow deployment.** When a new model version is ready (e.g., a retrained revenue model or an updated LLM prompt), deploy it alongside the production model in shadow mode. Both models receive the same inputs, but only the production model's output is served to users. Log both sets of predictions for comparison.

**Evaluation window.** After 7 days of shadow operation, compare the new model's MAE against the production model's MAE on actual revenue data. For the chat assistant, compare SQL correctness and response quality on the sampled queries. The new model must show a statistically significant improvement (paired t-test, p < 0.05) to proceed.

**Canary rollout.** If the shadow evaluation passes, route 10% of traffic to the new model (canary). Monitor error rates and latency for 48 hours. If the canary's MAE or error rate exceeds the production model's by more than 5%, auto-rollback to the production model. If the canary holds steady, gradually increase to 50%, then 100%. For the chat assistant, A/B testing additionally tracks user satisfaction signals (e.g., follow-up correction queries as a proxy for answer quality) alongside the automated SQL-correctness checks.

### C.4 Inference Latency Optimization

**Revenue model — batch prediction.** The revenue model predicts next-day values for all vehicles, so there is no need for real-time inference. Run a daily batch job (e.g., via Airflow or a cron-triggered script) that loads the latest telemetry, computes features, generates predictions for all 50 (or 100K at scale) vehicles, and writes results to a database table. Downstream consumers query the precomputed table — inference latency is zero at read time. At 100K vehicles, the batch job can be parallelized with Spark or Dask, partitioning by `vehicle_id`.

**Chat assistant — streaming and caching.** Enable LLM streaming so users see tokens as they arrive rather than waiting for the full response. Cache frequent or repeated queries in Redis with a 1-hour TTL — fleet dashboards often trigger the same aggregation queries (e.g., "total revenue yesterday", "top 5 vehicles by distance"). GPT-4o-mini is the default LLM specifically because its latency (~500ms first token) is significantly lower than larger models, while its accuracy on structured SQL generation is sufficient for this domain. For the SQLite database layer, the existing indexes on `(vehicle_id, date)` already ensure sub-millisecond query execution at the current fleet size; at 100K+ vehicles, migrate to PostgreSQL with partitioned tables by date. Additionally, precompute common aggregations (daily fleet totals, per-vehicle summaries) as materialized views so that the most frequent chat queries resolve to simple lookups rather than full table scans.
