# EV Fleet Revenue Prediction & Chat Analytics

Technical assessment: ML pipeline for next-day revenue prediction + GenAI chat assistant for fleet analytics.

## Project Structure

```
assessment/
├── data/
│   ├── telemetry_test_data.csv       # 16,800 hourly telemetry records (50 vehicles × 14 days)
│   └── daily_revenue_test_data.csv   # 700 daily revenue records (50 vehicles × 14 days)
├── src/
│   ├── pipeline/                     # Part A: ML pipeline
│   │   ├── data_cleaning.py          # Load, validate, clean telemetry & revenue
│   │   ├── feature_engineering.py    # Daily aggregation, lag features, feature selection
│   │   ├── model.py                  # Ridge, Random Forest, XGBoost
│   │   └── evaluation.py            # MAE/RMSE/MAPE/R², model comparison, reporting
│   └── chat/                         # Part B: GenAI chat assistant
│       ├── assistant.py              # LangChain SQL Agent orchestration
│       ├── llm_provider.py           # LLM factory (OpenAI / Anthropic / fake)
│       ├── data_store.py             # SQLite database abstraction
│       ├── guardrails.py             # Input/output validation
│       └── data_cleaning.py          # Reuses pipeline cleaning functions
├── notebooks/
│   ├── pipeline.ipynb                # Part A walkthrough (includes leakage & scaling discussion)
│   └── chat_assistant.ipynb          # Part B demo (includes LLM selection, RAG, guardrails, cost)
├── tests/
│   ├── test_pipeline/                # 82 tests for data cleaning, features, models, evaluation
│   └── test_chat/                    # 35 tests for assistant, guardrails, LLM provider
├── design_doc.md                     # Design document (Parts A, B, C — production readiness)
├── .env.example                      # API key template
└── pyproject.toml                    # Dependencies and project config
```

## Environment Setup

**Prerequisites:** Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
# Clone and enter the project
cd assessment

# Install dependencies
uv sync

# Set up API keys for the chat assistant (Part B)
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY or ANTHROPIC_API_KEY
```

## Running the Notebooks

Both notebooks are self-contained and run top-to-bottom. Open them in Jupyter or VS Code:

```bash
# Part A — ML Pipeline (no API key needed)
jupyter notebook notebooks/pipeline.ipynb

# Part B — Chat Assistant (requires OPENAI_API_KEY or ANTHROPIC_API_KEY in .env)
jupyter notebook notebooks/chat_assistant.ipynb
```

Each notebook serves as the single source of truth for its part — code, results, and design explanations are all inline.

## Design Document

[`design_doc.md`](design_doc.md) covers all three parts of the assessment: Part A (ML pipeline summary), Part B (chat assistant architecture), and Part C (production readiness — model monitoring, LLM monitoring, A/B testing, and latency optimization).

## Running Tests

```bash
uv run pytest tests/ -v
```

All 117 tests run without API keys (the chat tests use mocked LLM responses).
