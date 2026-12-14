## Summary

Describe the change and reference any related issue (`Closes #...`).

## Type of Change

- [ ] New feature (`feat:`)
- [ ] Bug fix (`fix:`)
- [ ] Documentation (`docs:`)
- [ ] Tests (`test:`)
- [ ] CI / Tooling (`ci:` / `chore:`)

## Verification Checklist

- [ ] `ruff check src tests` passes with 0 errors
- [ ] `ruff format --check src tests` passes
- [ ] `mypy src tests` passes in strict mode
- [ ] `pytest -v --cov=agentheal --cov-fail-under=85` passes 100% offline
- [ ] Zero comments in modified source files
- [ ] Documentation updated where applicable
