# Working on the G1 controller

Run commands from this checkout with `.venv-twist/bin/python`. Controller tests
live outside the default pytest discovery path. Run both suites with
`.venv-twist/bin/python -m pytest -q tests tests_controller`.

Use the pinned vendored sources, XML and checkpoint for parity work. The asset
manifest records their hashes and upstream revision. Keep reference generation,
tracker state, physics and optional demo rendering independently callable.
Record any deliberate upstream deviation in [the contract](docs/controller_contract.md).
Compare demos against the saved Linux Phase 1 runs and use fresh output directories.
