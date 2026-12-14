# Contributing to AgentHeal

Thank you for your interest in contributing to **AgentHeal**. Every contribution — from new failure detectors and framework adapters to documentation improvements and benchmark tasks — helps make tool-calling LLM agents more reliable.

## Development Setup

```bash
git clone https://github.com/NANIPRABHAS1302/agentheal.git
cd agentheal
python -m venv .venv
pip install -e ".[dev,docs]"
pre-commit install
```

To build the React/Vite dashboard locally:

```bash
cd dashboard
npm ci
npm run build
```

## Engineering Standards

1. **Python 3.10+ & Strict Typing**: All modules in `src/agentheal/` and `tests/` must pass `mypy src tests` under `strict = true`.
2. **Self-Documenting Source Code**: Keep source files clean, modular, and free of comments — prefer clear names, explicit types, and concise helper functions.
3. **100% Offline Deterministic Tests**: All unit tests and benchmark runs must execute offline with zero external API keys or network dependencies.
4. **Coverage & Lint Gates**: Pull requests must pass `ruff check`, `ruff format --check`, `mypy`, and `pytest --cov=agentheal --cov-fail-under=85`.
5. **Conventional Commits**: Use feature branches off `main` (never commit directly to `main`) and format commit messages as `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, or `ci:`.

## Verification Checklist Before Opening a PR

```bash
ruff check src tests
ruff format --check src tests
mypy src tests
pytest -v --cov=agentheal --cov-report=term-missing --cov-fail-under=85
agentheal bench --seed 42
```

## Finding an Issue

Browse the curated starter tasks in [Good First Issues](docs/community/good-first-issues.md) or check open GitHub issues tagged `good first issue`.
