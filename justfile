# Run the full test suite (stdlib unittest; pytest picks up the same tests)
test:
    uv run python -m unittest discover -s tests -v

# Zero-dependency smoke test of the fusion pipeline (mock transport, no GPU)
self-test:
    uv run python -m fusion_gateway.core --self-test

# Lint with ruff
lint:
    ruff check .

# Byte-compile every module (cheap syntax/import gate)
check:
    python3 -m py_compile fusion_gateway/*.py tests/*.py evals/*.py

# Lint, compile, test, smoke -- what CI runs
e2e: lint check test self-test

# Serve the gateway against a local OpenAI-compatible backend
run upstream="http://localhost:8000" port="8800":
    uv run fusion-gateway --upstream {{upstream}} --port {{port}}
