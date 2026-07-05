# LLM Query Router

An intelligent query routing system that analyzes the complexity of user queries and routes them to the most appropriate Claude model tier — optimizing for both cost and quality.

**Simple questions** go to Claude Haiku (fast, cheap). **Medium questions** go to Claude Sonnet (balanced). **Complex questions** go to Claude Opus (most capable).

## Key Learning Objectives

- Understand multi-model routing strategies that select different LLMs based on query complexity to balance capability with efficiency
- Learn cost optimization techniques for LLM APIs by directing simple queries to cheaper model tiers and reserving expensive models for complex tasks
- Explore latency-based routing principles that use faster, lighter models for straightforward requests to minimize response time
- Build query complexity analyzers that score natural language inputs across multiple dimensions such as vocabulary, length, and domain specificity
- Design weighted signal aggregation systems that combine independent heuristic scores into a single routing decision
- Implement fallback and retry strategies with typed exceptions and automatic retries for resilient LLM API communication
- Apply configuration-driven architecture patterns that externalize routing thresholds and weights for tuning without code changes
- Use Pydantic validation to enforce runtime configuration correctness and catch invalid settings at application startup
- Develop async API client patterns with non-blocking I/O for network-bound LLM calls using the Anthropic SDK
- Establish structured logging and observability practices for production monitoring of routing decisions and token usage

## How It Works

The router analyzes each query across **six complexity dimensions**:

| Signal | What It Measures |
|--------|-----------------|
| **Length** | Word count — longer queries tend to be more complex |
| **Vocabulary** | Richness of language (type-token ratio, word length) |
| **Domain Keywords** | Presence of technical, academic, code, or math terms |
| **Question Type** | Factual vs analytical vs reasoning questions |
| **Code/Math Presence** | Code blocks, math notation, programming patterns |
| **Multi-Step Reasoning** | Indicators of sequential or comparative analysis |

Each signal produces a normalized score (0.0–1.0). The weighted aggregate determines the routing:

- Score ≤ 0.3 → **Claude Haiku 4.5** ($1/$5 per 1M tokens)
- Score ≤ 0.7 → **Claude Sonnet 4.6** ($3/$15 per 1M tokens)
- Score > 0.7 → **Claude Opus 4.8** ($5/$25 per 1M tokens)

## Project Structure

```
ai-genai-llm-router/
├── pyproject.toml              # Project metadata, dependencies, tool config
├── config/
│   └── settings.yaml           # All runtime configuration (thresholds, models, logging)
├── src/
│   └── llm_router/
│       ├── main.py             # Entry point — CLI and convenience functions
│       ├── config/             # Configuration loading and Pydantic validation
│       │   ├── loader.py       # YAML loading with env var override support
│       │   └── schema.py       # Pydantic models that validate settings.yaml
│       ├── models/             # Immutable data structures
│       │   └── data_models.py  # Query, ComplexityResult, ModelTier, RouterResponse
│       ├── analyzer/           # Complexity analysis engine
│       │   ├── complexity.py   # ComplexityAnalyzer orchestrator class
│       │   └── signals.py      # Six pure signal scoring functions
│       ├── router/             # Routing orchestration
│       │   └── router.py       # QueryRouter — ties analysis to API dispatch
│       ├── client/             # Anthropic SDK wrapper
│       │   └── anthropic_client.py  # Typed errors, retries, logging
│       └── utils/              # Shared utilities
│           ├── logging.py      # Structured JSON/text logging setup
│           └── validators.py   # Input validation and sanitization
└── tests/                      # Unit tests mirroring src structure
    ├── conftest.py             # Shared fixtures
    ├── test_analyzer/          # Complexity scoring tests
    ├── test_client/            # API client tests (mocked SDK)
    ├── test_config/            # Config loading and validation tests
    ├── test_models/            # Data model tests
    ├── test_router/            # Router integration tests
    └── test_utils/             # Validator tests
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `anthropic` | ≥0.109.0 | Official Claude API SDK |
| `pyyaml` | ≥6.0.2 | Configuration file parsing |
| `pydantic` | ≥2.11.0 | Configuration validation |

**Dev dependencies:** pytest, pytest-cov, pytest-asyncio, pytest-mock, ruff, mypy

## Deployment

### Prerequisites

- Python 3.12 or higher (< 3.14)
- An Anthropic API key

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd ai-genai-llm-router

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install the package with dependencies
pip install -e .

# Install dev dependencies for testing
pip install -e ".[dev]"
```

### Configuration

1. Set your Anthropic API key as an environment variable:
   ```bash
   export ANTHROPIC_API_KEY="your-api-key-here"
   ```

2. Optionally customize `config/settings.yaml` or point to a different config:
   ```bash
   export LLM_ROUTER_CONFIG="/path/to/custom/settings.yaml"
   ```

### Running

```bash
# Route a query via CLI
python -m llm_router "What is the capital of France?"

# Route a complex query
python -m llm_router "Compare quicksort and mergesort, analyze their time complexity, and implement a hybrid approach in Python"
```

### Running Tests

```bash
# Run all tests with coverage
pytest --cov=src/llm_router tests/

# Run with verbose output
pytest -v tests/

# Run specific test module
pytest tests/test_analyzer/test_complexity.py

# Lint and type check
ruff check src/ tests/
mypy src/
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Your Anthropic API key for Claude access |
| `LLM_ROUTER_CONFIG` | No | Path to custom settings.yaml (defaults to `config/settings.yaml`) |

## Customization

All routing behavior is controlled by `config/settings.yaml`:

- **Adjust thresholds** — Change `routing.haiku_max_threshold` and `routing.sonnet_max_threshold` to shift more/fewer queries to each tier
- **Tune signal weights** — Modify `analysis.weights` to emphasize different complexity dimensions (must sum to 1.0)
- **Add domain keywords** — Extend the keyword lists under `analysis.domain_keywords` for your specific domain
- **Change log level** — Set `logging.level` to `DEBUG` for detailed diagnostics or `ERROR` for production silence
- **Adjust API behavior** — Modify `client.max_retries` and `client.timeout_seconds` for your network conditions

## End-to-End Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           USER QUERY INPUT                                   │
│                  "Compare quicksort and mergesort..."                        │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. INPUT VALIDATION  (validators.py)                                        │
│     • Sanitize and validate query text                                       │
│     • Create immutable Query dataclass                                       │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  2. COMPLEXITY ANALYSIS  (analyzer/complexity.py + analyzer/signals.py)       │
│                                                                              │
│  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌────┐ ┌────┐    │
│  │  Length   │ │  Vocab    │ │  Domain   │ │  Question │ │Code│ │Multi│    │
│  │  Signal   │ │  Signal   │ │  Keywords │ │   Type    │ │Math│ │Step │    │
│  │  (0.15)   │ │  (0.10)   │ │  (0.25)   │ │  (0.20)   │ │(.20)│ │(.10)│    │
│  └─────┬─────┘ └─────┬─────┘ └─────┬─────┘ └─────┬─────┘ └──┬─┘ └──┬─┘    │
│        │              │              │              │           │       │      │
│        └──────────────┴──────────────┴──────┬──────┴───────────┴───────┘      │
│                                             │                                 │
│                                             ▼                                 │
│                                   Weighted Aggregate                          │
│                                   Score (0.0 – 1.0)                           │
└─────────────────────────────────────────────┬───────────────────────────────┘
                                              │
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  3. TIER SELECTION  (router/router.py)                                       │
│                                                                              │
│     Score ≤ 0.3 ──────► HAIKU    (fast, low cost)                            │
│     Score ≤ 0.7 ──────► SONNET   (balanced)                                  │
│     Score > 0.7 ──────► OPUS     (most capable)                              │
└─────────────────────────────────────────────┬───────────────────────────────┘
                                              │
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  4. API DISPATCH  (client/anthropic_client.py)                                │
│                                                                              │
│     • Send query to selected Claude model via Anthropic SDK                  │
│     • Retry on transient failures (rate limit, network)                      │
│     • Structured error handling with typed exceptions                        │
└─────────────────────────────────────────────┬───────────────────────────────┘
                                              │
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  5. RESPONSE  (models/data_models.py → RouterResponse)                       │
│                                                                              │
│     • Model answer text                                                      │
│     • Token usage (input / output)                                           │
│     • Estimated cost in USD                                                  │
│     • Selected model ID and tier                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Architecture Decisions

- **Pydantic v2** for configuration validation — catches invalid settings at startup, not runtime
- **Frozen dataclasses** for all data models — immutable, thread-safe, hashable
- **Pure signal functions** — each scorer is independently testable with no side effects
- **Async API client** — non-blocking I/O for the network-bound API calls
- **Structured JSON logging** — machine-parseable logs for production; text format for development
- **No hardcoded secrets** — API key sourced exclusively from environment variables
