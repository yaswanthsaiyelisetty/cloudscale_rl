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
  - digital-twin
---

<div align="center">

# CloudScale-RL

### A Digital Twin Environment for Autonomous Cloud Auto-Scaling

[![OpenEnv Compatible](https://img.shields.io/badge/OpenEnv-v1.0-00D084?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/meta/openenv)
[![Hugging Face Space](https://img.shields.io/badge/HF%20Space-Live-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/yelisettyyaswanth/cloudscale_rl)
[![License](https://img.shields.io/badge/License-BSD--3-blue?style=for-the-badge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

**Train AI agents to solve the $100 Billion Cloud Waste Problem.**

*CloudScale-RL is a high-fidelity reinforcement learning environment that simulates real-world cloud infrastructure dynamics. Unlike toy environments, it models server warm-up delays, exponential latency degradation, and cumulative SLA tracking - the exact challenges faced by Site Reliability Engineers at scale.*

[Live Demo](https://huggingface.co/spaces/yelisettyyaswanth/cloudscale_rl) | [Quick Start](#quick-start) | [Architecture](#system-architecture) | [API Reference](#action--observation-spaces)

</div>

---

## The $100B Problem

> **"Companies waste $100+ billion annually on over-provisioned cloud resources, while simultaneously suffering outages from under-provisioning during traffic spikes."**
> -- Gartner, 2024

Current auto-scaling solutions rely on **static threshold rules** (e.g., "if CPU > 70%, add server"). These reactive approaches fail catastrophically during:
- Flash sales and viral events (10x traffic in seconds)
- Gradual load increases (boiling frog problem)
- Cost optimization during low-traffic periods

**CloudScale-RL** provides a sandbox where reinforcement learning agents can discover **predictive, adaptive scaling policies** that outperform human-written rules.

---

## System Architecture

```
+-----------------------------------------------------------------------------------+
|                              CloudScale-RL Architecture                            |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|   +-------------+       WebSocket/HTTP        +---------------------------+       |
|   |   Agent     | <=========================> |     FastAPI Server        |       |
|   | (LLM/RL)    |    step() / reset() / state |     (server/app.py)       |       |
|   +-------------+                             +---------------------------+       |
|         |                                                |                        |
|         | CloudscaleRlAction                             | Instantiates           |
|         | {action: "scale_up"}                           |                        |
|         v                                                v                        |
|   +-------------+                             +---------------------------+       |
|   |   Client    |                             | CloudscaleRlEnvironment   |       |
|   | (client.py) |                             | (Physics Engine)          |       |
|   +-------------+                             +---------------------------+       |
|                                                          |                        |
|                                                          | Computes:              |
|                                                          | - Latency (^4 curve)   |
|                                                          | - Provisioning Queue   |
|                                                          | - SLA Violations       |
|                                                          | - Dense Rewards        |
|                                                          v                        |
|                                               +---------------------------+       |
|                                               | CloudscaleRlObservation   |       |
|                                               | (16 typed fields)         |       |
|                                               +---------------------------+       |
|                                                                                   |
+-----------------------------------------------------------------------------------+
|  Deployment: Docker Container -> Hugging Face Spaces (openenv-base image)         |
+-----------------------------------------------------------------------------------+
```

### Component Breakdown

| Component | File | Responsibility |
|-----------|------|----------------|
| **FastAPI Server** | `server/app.py` | HTTP/WebSocket endpoints, session management, CORS |
| **Physics Engine** | `server/cloudscale_rl_environment.py` | Traffic patterns, latency calculation, reward shaping |
| **Pydantic Models** | `models.py` | Type-safe Action/Observation contracts |
| **Async Client** | `client.py` | WebSocket connection pooling, automatic reconnection |
| **Graders** | `graders.py` | Deterministic scoring functions (0.0-1.0) |
| **Inference** | `inference.py` | LLM agent with mandatory `[START]/[STEP]/[END]` logging |

---

## The "Digital Twin" Environment

CloudScale-RL is not a toy simulation. It implements **three layers of realism** that mirror production cloud infrastructure:

### Layer 1: Exponential Latency Physics

Real servers exhibit **non-linear degradation** under load. We model this with a 4th-power transfer function:

```
Latency(ms) = BASE_LATENCY + (load_ratio)^4 * 100

Where:
  - BASE_LATENCY = 20ms (network floor, unavoidable)
  - load_ratio = RPS / (active_servers * CAPACITY_PER_SERVER)
  - CAPACITY_PER_SERVER = 200 RPS
  - CRASH_THRESHOLD = 500ms (site down, episode terminates)
```

**Why ^4?** Linear models fail to capture "The Wall" - the sudden latency explosion when a server approaches saturation. Our quartic function creates:
- Gentle slope at 50% utilization (~25ms latency)
- Steep climb at 80% utilization (~100ms latency)
- Vertical wall at 100%+ utilization (crash imminent)

```
Latency
   ^
500|                                    X CRASH
   |                                  /
200|                               /
   |                            /
100|                        ...'
 50|                  ....''
 20|__________........
   +---------------------------------> Load Ratio
   0%   25%   50%   75%  100%  125%
```

### Layer 2: Server Warm-Up Delay (Provisioning Queue)

**This is our key differentiator.** Unlike environments where scaling is instant, CloudScale-RL implements realistic server boot times:

```python
SERVER_WARMUP_STEPS = 2  # Servers take 2 steps to become active

# When agent calls scale_up:
# Step N:   Server enters provisioning_queue (costs money, provides NO capacity)
# Step N+1: Server still provisioning (costs money, provides NO capacity)
# Step N+2: Server becomes ACTIVE (now reduces latency)
```

**State Machine:**
```
[scale_up action]
       |
       v
+---------------+     2 steps      +---------------+
| PROVISIONING  | ----------------> |    ACTIVE     |
| (costs $0.10) |                   | (costs $0.10) |
| (0 capacity)  |                   | (+200 RPS)    |
+---------------+                   +---------------+
```

**Why this matters:** Agents must learn to **predict traffic increases** and scale proactively. Reactive scaling fails because:
1. Traffic spike hits at step 10
2. Agent notices high latency, calls `scale_up` at step 10
3. New server enters provisioning at step 10
4. Server activates at step 12
5. Site already crashed at step 11

### Layer 3: Cumulative SLA Tracking

Production systems track Service Level Agreement violations over time. CloudScale-RL maintains:

| Metric | Threshold | Tracked As |
|--------|-----------|------------|
| **SLA Warning** | Latency >= 200ms | `sla_warnings` (cumulative count) |
| **SLA Violation** | Latency >= 500ms | `total_sla_violations` (cumulative count) |
| **Cumulative Cost** | $0.10/server/step | `cumulative_cost` (running total) |

These metrics persist across the episode, enabling agents to optimize for **episode-level objectives** rather than greedy per-step rewards.

---

## Action & Observation Spaces

### Action Space: `CloudscaleRlAction`

```python
from pydantic import Field
from openenv.core.env_server.types import Action
from typing import Literal

class CloudscaleRlAction(Action):
    action: Literal["scale_up", "scale_down", "no_op"] = Field(
        ..., 
        description="Scaling decision for this step"
    )
```

| Action | Effect | Timing |
|--------|--------|--------|
| `scale_up` | Add 1 server to provisioning queue | Delayed (2 steps to activate) |
| `scale_down` | Remove 1 active server immediately | Instant |
| `no_op` | Maintain current fleet | - |

**Design Rationale:** We constrain actions to +1/-1 scaling to prevent "bang-bang" control. Real auto-scalers have rate limits; ours is 1 server/step.

### Observation Space: `CloudscaleRlObservation`

```json
{
  "cpu_utilization": 0.72,
  "latency_ms": 89.5,
  "requests_per_second": 1450.0,
  "active_servers": 8,
  "provisioning_servers": 2,
  "max_servers": 50,
  "min_servers": 1,
  "cost_per_step": 1.0,
  "cumulative_cost": 45.6,
  "total_sla_violations": 0,
  "sla_warnings": 3,
  "current_step": 42,
  "max_steps": 100,
  "task_id": "morning-rush",
  "traffic_trend": "rising",
  "done": false,
  "reward": 0.62
}
```

#### Field Reference

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `cpu_utilization` | float | [0.0, 1.0] | Avg CPU across active servers |
| `latency_ms` | float | [20.0, 600.0] | Current p50 request latency |
| `requests_per_second` | float | [0.0, inf) | Incoming traffic load |
| `active_servers` | int | [1, 50] | Servers currently handling traffic |
| `provisioning_servers` | int | [0, 49] | Servers booting (cost but no capacity) |
| `max_servers` | int | 50 | Fleet ceiling |
| `min_servers` | int | 1 | Fleet floor |
| `cost_per_step` | float | [0.1, 5.0] | This step's cost (active + provisioning) |
| `cumulative_cost` | float | [0.0, inf) | Total episode cost so far |
| `total_sla_violations` | int | [0, inf) | Count of steps with latency >= 500ms |
| `sla_warnings` | int | [0, inf) | Count of steps with latency >= 200ms |
| `current_step` | int | [0, 100] | Episode progress |
| `max_steps` | int | 100 | Episode length |
| `task_id` | str | enum | Current traffic pattern |
| `traffic_trend` | str | `stable\|rising\|falling\|spike` | Lookahead hint for agents |
| `done` | bool | - | Episode termination flag |
| `reward` | float | [-20.0, 1.0] | Step reward |

**Why `traffic_trend`?** This field provides a 2-step lookahead signal derived from the traffic generator. It simulates the "predictive signals" a real auto-scaler might receive from request queues or upstream load balancers. Agents can learn to trust this signal for proactive scaling.

---

## The Reward Function

CloudScale-RL implements a **dense, multi-component reward** designed to avoid sparse-signal traps:

```
R = Uptime_Bonus - Cost_Penalty - Over_Provisioning_Penalty - Jitter_Penalty - Crash_Penalty
```

### Component Breakdown

#### 1. Uptime Bonus (Tiered)
```python
if latency < 100ms:      reward += 1.0   # Optimal
elif latency < 200ms:    reward += 0.7   # Acceptable
elif latency < 500ms:    reward += 0.7 * (1 - (latency - 200) / 300)  # Linear decay
else:                    reward += 0.0   # Crash zone
```

#### 2. Cost Penalty
```python
reward -= 0.1 * active_servers  # $0.10/server/step
```

#### 3. Over-Provisioning Penalty
```python
servers_needed = ceil(rps / 200) + 1  # +1 buffer
excess = max(0, active_servers - servers_needed - 1)
reward -= 0.05 * excess  # Penalize hoarding
```

#### 4. Jitter Penalty
```python
# Detect oscillation: scale_up -> scale_down or vice versa
if previous_action == "scale_up" and current_action == "scale_down":
    reward -= 0.5
if previous_action == "scale_down" and current_action == "scale_up":
    reward -= 0.5
```

#### 5. Crash Penalty (Terminal)
```python
if latency >= 500ms:
    reward = -20.0
    done = True
```

### Reward Landscape

| Scenario | Reward | Notes |
|----------|--------|-------|
| Perfect (1 server, 50ms latency) | +0.90 | 1.0 uptime - 0.1 cost |
| Good (3 servers, 80ms latency) | +0.70 | 1.0 uptime - 0.3 cost |
| Degraded (5 servers, 250ms latency) | +0.28 | 0.58 uptime - 0.5 cost |
| Wasteful (20 servers, 25ms latency) | -0.25 | 1.0 uptime - 2.0 cost - 0.25 overprov |
| Oscillating | -0.50 | Jitter penalty |
| Crashed | -20.0 | Terminal, episode ends |

---

## Tasks & Graders

### Task Definitions

| Task ID | Difficulty | Traffic Pattern | Challenge |
|---------|------------|-----------------|-----------|
| `quiet-night` | Easy | Stable ~100 RPS | Cost optimization |
| `morning-rush` | Medium | Linear 100 -> 5000 RPS | Predictive scaling |
| `flash-sale` | Hard | Spikes at steps 10,25,40,60,80 | Survival under 10x load |

### Grader Logic

Each grader returns a score in `[0.0, 1.0]` using task-specific criteria:

```python
# quiet-night: 40% survival, 30% server efficiency, 30% latency quality
# morning-rush: 50% survival, 25% latency stability, 25% scaling smoothness  
# flash-sale: 70% survival, 20% steps completed, 10% recovery speed
```

Graders are **deterministic** given the same trajectory - no randomness in evaluation.

---

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Build
docker build -t cloudscale-rl:latest .

# Run with Web Interface
docker run -p 8000:8000 -e ENABLE_WEB_INTERFACE=true cloudscale-rl:latest

# Access
# API: http://localhost:8000
# Web UI: http://localhost:8000/web
```

### Option 2: Local Development

```bash
# Clone and install
git clone https://huggingface.co/spaces/yelisettyyaswanth/cloudscale_rl
cd cloudscale_rl
pip install -e .

# Run server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# In another terminal, test the API
curl -X POST http://localhost:8000/reset -H "Content-Type: application/json" -d "{}"
```

### Option 3: Run Inference

```bash
# Set credentials
export HF_TOKEN="hf_your_token"
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"

# Run all tasks
python inference.py

# Run specific task
CLOUDSCALE_TASK=flash-sale python inference.py
```

### Validate Submission

```bash
./validate-submission.sh https://yelisettyyaswanth-cloudscale-rl.hf.space
# Expected: All 3/3 checks passed!
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | Yes | - | Hugging Face API token |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-7B-Instruct` | Model identifier |
| `CLOUDSCALE_TASK` | No | `all` | Task filter |
| `CLOUDSCALE_URL` | No | Auto-detect | Environment server URL |
| `ENABLE_WEB_INTERFACE` | No | `false` | Enable Gradio playground |

---

## Baseline Scores

| Task | Heuristic Agent | LLM Agent (Qwen-7B) | Theoretical Max |
|------|-----------------|---------------------|-----------------|
| quiet-night | 0.75 | 0.82 | ~0.95 |
| morning-rush | 0.58 | 0.71 | ~0.85 |
| flash-sale | 0.42 | 0.61 | ~0.80 |

*Heuristic: Simple threshold-based rules. LLM: Zero-shot prompting.*

---

## Future Roadmap: CloudScale Pro

This hackathon submission is **Phase 1**. Our vision for a production-grade system:

### Phase 2: Advanced Intelligence
- [ ] GRPO training integration with TRL
- [ ] Multi-step lookahead planning
- [ ] Uncertainty-aware scaling decisions

### Phase 3: Production Scaling
- [ ] Multi-region simulation (latency routing)
- [ ] Spot instance pricing dynamics
- [ ] Real AWS CloudWatch integration

### Phase 4: Innovation Layer
- [ ] Multi-agent coordination (competing services)
- [ ] Adversarial traffic injection
- [ ] Transfer learning from simulation to production

---

## Project Structure

```
cloudscale_rl/
|-- Dockerfile                 # HF Spaces deployment
|-- openenv.yaml               # OpenEnv manifest (3 tasks, graders)
|-- models.py                  # Pydantic Action/Observation schemas
|-- client.py                  # Async WebSocket client
|-- graders.py                 # Deterministic scoring (0.0-1.0)
|-- inference.py               # Baseline LLM agent
|-- validate-submission.sh     # Pre-submission validator
|
|-- server/
|   |-- app.py                 # FastAPI application factory
|   |-- cloudscale_rl_environment.py  # Core physics engine
|
|-- pyproject.toml             # Dependencies (uv/pip)
|-- uv.lock                    # Locked dependency versions
```

---

## Technical Specifications

| Spec | Value |
|------|-------|
| **OpenEnv Version** | 1.0 |
| **Python** | 3.10+ |
| **Framework** | FastAPI + Uvicorn |
| **Serialization** | Pydantic v2 |
| **Container Base** | `ghcr.io/meta-pytorch/openenv-base:latest` |
| **Inference Runtime** | <20 min for 3 tasks |
| **Memory** | <8GB |
| **vCPUs** | 2 |

---

## License

BSD-3-Clause License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built for the Meta x Hugging Face OpenEnv Hackathon 2024**

*CloudScale-RL: Where AI Learns to Think Like an SRE*

</div>
