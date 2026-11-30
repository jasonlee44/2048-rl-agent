# 2048 RL Agent

CS 175 project comparing DQN, Double DQN, and Prioritized Experience Replay on 2048.

## Setup

Use Python 3.12. Clone the repo and run the following from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Windows, use `python -m venv .venv` to create the environment and activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```



Check that everything is installed:

```bash
python -c "import torch, gymnasium, gymnasium_2048; print('OK')"
```

Make sure the venv is activated whenever working on the project. If you install any new dependencies, update `requirements.txt`.