.PHONY: check test analyze report replay arcade

# Fast gates that need only numpy/scipy/pytest: suitable for a clean checkout and CI.
check: test
	python3 -m compileall -q xemb scripts tests
	python3 scripts/validate_artifacts.py

test:
	python3 -m pytest -q tests

# Seed-aware statistics and failure decomposition from results/rollouts/.
analyze:
	python3 scripts/analyze.py

# Works with the committed evidence only; no simulator or checkpoint required.
replay:
	python3 scripts/serve_replay.py

# Requires the MuJoCo runtime and policy checkpoints.
arcade:
	python3 scripts/serve.py --port 8765
