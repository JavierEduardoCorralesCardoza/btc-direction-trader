# BTC Direction Trader - Makefile
# Common development tasks

.PHONY: help install-dev test lint type-check format run run-dry-run run-once clean

# Default target
help:
	@echo "BTC Direction Trader - Available targets:"
	@echo "  install-dev     - Install development dependencies"
	@echo "  test           - Run all tests with pytest"
	@echo "  lint           - Run ruff linter"
	@echo "  type-check     - Run mypy type checker"
	@echo "  format         - Format code with black"
	@echo "  run            - Run trading loop (paper trading)"
	@echo "  run-dry-run    - Run trading loop in dry-run mode (no trades placed)"
	@echo "  run-once       - Run single trading cycle and exit"
	@echo "  clean          - Clean cache and build artifacts"

# Install development dependencies
install-dev:
	pip3 install -e ".[dev]"

# Run tests
test:
	python3 -m pytest tests/ -v --tb=short

# Run linter
lint:
	python3 -m ruff check src/ tests/ scripts/

# Run type checker
type-check:
	python3 -m mypy src/ scripts/

# Format code
format:
	python3 -m black src/ tests/ scripts/

# Run trading loop (paper trading)
run:
	python3 -m scripts.trading_loop

# Run in dry-run mode (simulation only, no trades written)
run-dry-run:
	python3 -m scripts.trading_loop --dry-run

# Run single cycle and exit (useful for testing/cron)
run-once:
	python3 -m scripts.trading_loop --once

# Run with custom scan interval (e.g., make run-custom INTERVAL=60)
run-custom:
	python3 -m scripts.trading_loop --scan-interval $(INTERVAL)

# Clean cache and build artifacts
clean:
	rm -rf __pycache__ src/__pycache__ scripts/__pycache__ tests/__pycache__
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

# Full check: lint, type-check, test
check: lint type-check test
	@echo "All checks passed!"

# Quick validation: format + lint
validate: format lint
	@echo "Code formatted and linted!"