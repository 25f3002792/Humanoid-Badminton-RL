# Working on the G1 controller

Run commands from this checkout with `.venv-twist/bin/python`. Controller tests
live outside the default pytest discovery path. Run both suites with
`.venv-twist/bin/python -m pytest -q tests tests_controller`.

Use the pinned vendored sources, XML and checkpoint for parity work. The asset
manifest records their hashes and upstream revision. Keep reference generation,
tracker state, physics and optional demo rendering independently callable.
Record any deliberate upstream deviation in [the contract](docs/controller_contract.md).
Compare demos against the saved Linux Phase 1 runs and use fresh output directories.

## Development and efficiency protocol

Environment:
- WSL Ubuntu, Python 3.12.
- Interpreter: .venv-twist/bin/python
- MuJoCo 3.3.7, PyTorch 2.6.0+cu126.
- RTX 3050 Laptop GPU, 4GB VRAM.
- CPU inference default for TWIST.
- Work on main. Never commit or push unless explicitly requested.

Architecture:
- Frozen pretrained TWIST controller.
- Unitree G1, 25 actuators, 23 neural outputs.
- 33-value coherent motion references.
- 50Hz controller, 1kHz physics.
- Preserve controller contracts and checkpoint integrity.
- Preserve the original generic badminton baseline.
- See docs/controller_contract.md and docs/swing_feasibility.md
  when relevant.

Execution:
- Inspect only relevant files and dependencies.
- Reuse existing implementations.
- Avoid unrelated refactoring and repeated repository audits.
- Do not reinstall working dependencies or recreate environments.
- Do not modify downloaded upstream assets.
- Preserve unrelated user changes and untracked files.
- Avoid unnecessary subagents.
- Keep planning concise and proceed with implementation.
- Prefer headless validation.
- Use deterministic seeds and reproducible configurations.
- Save generated experiment artifacts under ignored runs/.
- Avoid printing large datasets, arrays or repetitive logs.
- Automate repeated experiments through scripts.
- Run targeted tests during development.
- Run the full regression suite at milestone completion.
- Never weaken tests or fabricate experimental evidence.
- Do not initiate expensive training or large downloads without approval.

Reporting:
- Update only documentation affected by the current task.
- Avoid repeating existing architecture descriptions.
- Default final response under 200 words.
- Report changed files, measured results, failures and exact run commands.
- Expand only when necessary to explain a blocker or correctness issue.