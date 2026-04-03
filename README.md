---
title: CloudScale-RL Environment
emoji: "🚀"
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - auto-scaling
  - cloud-infrastructure
---

# CloudScale-RL: Autonomous Cloud Auto-Scaling Environment

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-green.svg)](https://github.com/meta/openenv)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

> **CloudScale-RL is a Cloud Resource Optimizer balancing cost and performance.**

A high-fidelity **Reinforcement Learning environment** that simulates the critical trade-off in cloud computing: **Performance vs. Cost**. Train AI agents to learn autonomous auto-scaling strategies that maintain 99.9% uptime with minimum financial expenditure.

## [TARGET] The Problem: The Efficiency Gap

Modern cloud infrastructure suffers from:
- **Over-provisioning**: Companies waste billions on idle servers to prevent crashes
- **Under-provisioning**: Traffic spikes lead to high latency and "Site Down" events

**CloudScale-RL** provides a sandbox where RL agents can learn to balance these competing objectives.

## [SCIENCE] Physics Model

The environment uses a realistic **transfer function** so agents can sense "pressure":

```
Latency = 20ms + (RPS / (Servers x 200))^4
```

- **Base Latency**: 20ms (unavoidable network floor)
- **Capacity per Server**: 200 RPS
- **Crash Threshold**: 500ms latency = site down!
- **The Wall**: When load exceeds capacity, latency explodes exponentially

## [GAME] Action Space

| Action | Description |
|--------|-------------|
| `scale_up` | Add one server to the pool |
| `scale_down` | Remove one server (minimum 1) |
| `no_op` | Keep current server count |

```python
from models import CloudscaleRlAction

action = CloudscaleRlAction(action="scale_up")
```

## [EYE] Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `cpu_utilization` | float | Average CPU across servers (0.0-1.0) |
| `latency_ms` | float | Current request latency |
| `requests_per_second` | float | Incoming traffic load |
| `active_servers` | int | Number of running servers |
| `cost_per_step` | float | Cost this step ($0.10/server/step) |
| `traffic_trend` | str | "stable", "rising", "falling", or "spike" |
| `current_step` | int | Current step in episode |

## [BOLT] Reward Function (Dense Feedback)

```
R = Uptime_Bonus - Cost_Penalty - Jitter_Penalty - Crash_Fine
```

| Component | Value | Trigger |
|-----------|-------|---------|
| Uptime Bonus | +1.0 | Latency < 200ms |
| Performance Decay | 1.0->0.0 | Linear as latency: 200ms->500ms |
| Cost Penalty | -0.1 x servers | Per step |
| Jitter Penalty | -0.5 | Oscillation (up->down->up) |
| Crash Fine | -20.0 | Terminal (site down) |

## [TASKS] Tasks (Easy -> Medium -> Hard)

### Task 01: Quiet Night (Easy)
- **Traffic**: Stable ~100 RPS
- **Goal**: Cost minimization
- **Strategy**: Use minimum servers, avoid over-provisioning

### Task 02: Morning Rush (Medium)
- **Traffic**: Linear increase 100 -> 5000+ RPS
- **Goal**: Predictive scaling
- **Strategy**: Scale up BEFORE latency spikes

### Task 03: Flash Sale (Hard)
- **Traffic**: Sudden 10x spikes (+4000 RPS)
- **Goal**: Survival and rapid recovery
- **Strategy**: Detect spikes early, scale aggressively, recover quickly

## [ROCKET] Quick Start

### Using Docker

```bash
# Build the image
docker build -t cloudscale_rl-env:latest .

# Run the server
docker run -p 8000:8000 cloudscale_rl-env:latest
```

### Using the Client

```python
from client import CloudscaleRlEnv
from models import CloudscaleRlAction

# Connect to the environment
with CloudscaleRlEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(f"Initial: {result.observation.latency_ms}ms, {result.observation.active_servers} servers")
    
    for step in range(100):
        # Your agent logic here
        if result.observation.cpu_utilization > 0.7:
            action = CloudscaleRlAction(action="scale_up")
        elif result.observation.cpu_utilization < 0.3:
            action = CloudscaleRlAction(action="scale_down")
        else:
            action = CloudscaleRlAction(action="no_op")
        
        result = env.step(action)
        print(f"Step {step}: reward={result.reward:.2f}, latency={result.observation.latency_ms:.1f}ms")
        
        if result.done:
            print("Episode ended!" + (" CRASHED!" if result.observation.metadata.get("crash") else ""))
            break
```

### Running Inference

```bash
# Set your HF token
export HF_TOKEN="your_token_here"

# Run all tasks
python inference.py

# Run specific task
CLOUDSCALE_TASK=flash-sale python inference.py
```

## [CHART] Baseline Scores

| Task | Heuristic Agent | LLM Agent (Qwen-72B) |
|------|-----------------|----------------------|
| quiet-night | 0.75 | 0.85 |
| morning-rush | 0.60 | 0.78 |
| flash-sale | 0.45 | 0.65 |

## [BUILD] Project Structure

```
cloudscale_rl/
|-- openenv.yaml           # OpenEnv manifest with tasks
|-- models.py              # Action and Observation Pydantic models
|-- client.py              # CloudscaleRlEnv client
|-- graders.py             # Deterministic grading functions
|-- inference.py           # Baseline inference script
|-- server/
|   |-- app.py             # FastAPI application
|   |-- cloudscale_rl_environment.py  # Core physics engine
|-- Dockerfile             # Container definition
```

## [WRENCH] Development

```bash
# Install dependencies
pip install -e .

# Run locally
uvicorn server.app:app --reload

# Validate OpenEnv compliance
openenv validate
```

## [MEMO] Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | HF Router |
| `MODEL_NAME` | Model identifier | Qwen/Qwen2.5-72B-Instruct |
| `HF_TOKEN` | Hugging Face token | (required) |
| `CLOUDSCALE_TASK` | Task to run | all |
| `IMAGE_NAME` | Docker image name | cloudscale_rl-env:latest |

## [GRAD] Training with GRPO

CloudScale-RL is designed for **Group Relative Policy Optimization (GRPO)** training:

```python
# Example training setup (TRL)
from trl import GRPOTrainer

trainer = GRPOTrainer(
    model=model,
    reward_model=cloudscale_reward_fn,
    ...
)
```

## [BOOKS] References

- OpenEnv Framework: [github.com/meta/openenv](https://github.com/meta/openenv)
- GRPO Paper: [arxiv.org/abs/...](https://arxiv.org)

## [DOC] License

BSD-3-Clause License. See [LICENSE](LICENSE) for details.
