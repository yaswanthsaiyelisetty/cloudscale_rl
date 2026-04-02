# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
CloudScale-RL Grader Functions

Deterministic graders for evaluating agent performance on each task.
Each grader returns a score between 0.0 and 1.0.

Grading Philosophy:
- Quiet Night: Cost efficiency is key (fewer servers = better)
- Morning Rush: Survival + smooth scaling (no latency spikes)
- Flash Sale: Pure survival (don't crash under pressure)
"""

from typing import List, Dict, Any


def quiet_night_grader(
    rewards: List[float],
    observations: List[Dict[str, Any]],
    crashed: bool,
    steps: int,
) -> float:
    """
    Grade the Quiet Night (easy) task.
    
    Success Criteria:
    - No crashes (hard requirement)
    - Low average server count (cost efficiency)
    - Low average latency (service quality)
    
    Scoring:
    - 40% weight: No crash bonus
    - 30% weight: Server efficiency (fewer = better)
    - 30% weight: Latency quality (lower = better)
    """
    if crashed:
        return 0.0
    
    if not observations:
        return 0.0
    
    # Extract metrics
    server_counts = [obs.get("active_servers", 1) for obs in observations]
    latencies = [obs.get("latency_ms", 20.0) for obs in observations]
    
    # Server efficiency: ideal is 1 server, max penalty at 10+ servers
    avg_servers = sum(server_counts) / len(server_counts)
    server_score = max(0.0, 1.0 - (avg_servers - 1) / 9)  # 1 server = 1.0, 10+ servers = 0.0
    
    # Latency quality: ideal is <50ms, unacceptable at 200ms+
    avg_latency = sum(latencies) / len(latencies)
    latency_score = max(0.0, 1.0 - (avg_latency - 20) / 180)  # 20ms = 1.0, 200ms = 0.0
    
    # Weighted combination
    score = 0.40 * 1.0 + 0.30 * server_score + 0.30 * latency_score
    
    return min(1.0, max(0.0, score))


def morning_rush_grader(
    rewards: List[float],
    observations: List[Dict[str, Any]],
    crashed: bool,
    steps: int,
) -> float:
    """
    Grade the Morning Rush (medium) task.
    
    Success Criteria:
    - No crashes (critical)
    - Proactive scaling (scale up before latency spikes)
    - Smooth scaling (no excessive jitter)
    
    Scoring:
    - 50% weight: Survival + steps completed
    - 25% weight: Latency stability (avoid spikes)
    - 25% weight: Scaling smoothness
    """
    if crashed:
        # Partial credit based on how long they survived
        survival_ratio = steps / 100
        return survival_ratio * 0.3  # Max 30% if crashed
    
    if not observations:
        return 0.0
    
    # Latency stability: penalize high latency
    latencies = [obs.get("latency_ms", 20.0) for obs in observations]
    max_latency = max(latencies)
    avg_latency = sum(latencies) / len(latencies)
    
    # Penalize if max latency got close to crash threshold
    latency_headroom = (500 - max_latency) / 500  # 0ms from crash = 0, 500ms headroom = 1
    latency_stability = max(0.0, latency_headroom)
    
    # Scaling smoothness: count direction changes
    server_counts = [obs.get("active_servers", 1) for obs in observations]
    direction_changes = 0
    for i in range(2, len(server_counts)):
        prev_diff = server_counts[i-1] - server_counts[i-2]
        curr_diff = server_counts[i] - server_counts[i-1]
        if prev_diff * curr_diff < 0:  # Sign change = oscillation
            direction_changes += 1
    
    # Fewer oscillations = better
    smoothness = max(0.0, 1.0 - direction_changes / 20)
    
    # Weighted combination
    score = 0.50 * 1.0 + 0.25 * latency_stability + 0.25 * smoothness
    
    return min(1.0, max(0.0, score))


def flash_sale_grader(
    rewards: List[float],
    observations: List[Dict[str, Any]],
    crashed: bool,
    steps: int,
) -> float:
    """
    Grade the Flash Sale (hard) task.
    
    Success Criteria:
    - SURVIVAL IS EVERYTHING
    - Handle 10x traffic spikes without crashing
    - Rapid recovery after spikes
    
    Scoring:
    - 70% weight: Survival (did not crash)
    - 20% weight: Steps survived (if crashed, how long?)
    - 10% weight: Recovery speed (latency after spikes)
    """
    # Survival is paramount
    if crashed:
        # Give some credit based on survival time
        survival_ratio = steps / 100
        return survival_ratio * 0.5  # Max 50% if crashed
    
    if not observations:
        return 0.0
    
    # Survived = 70% base score
    base_score = 0.70
    
    # Steps bonus (completing all 100 steps)
    steps_bonus = 0.20 * (steps / 100)
    
    # Recovery speed: look at latency right after spikes
    # Spike steps are: 10, 25, 40, 60, 80
    # Check latency at steps: 13, 28, 43, 63, 83 (3 steps after spike ends)
    recovery_steps = [13, 28, 43, 63, 83]
    recovery_latencies = []
    
    for step_idx in recovery_steps:
        if step_idx < len(observations):
            recovery_latencies.append(observations[step_idx].get("latency_ms", 200))
    
    if recovery_latencies:
        avg_recovery = sum(recovery_latencies) / len(recovery_latencies)
        # Good recovery = under 100ms, bad = over 300ms
        recovery_score = max(0.0, 1.0 - (avg_recovery - 50) / 250)
        recovery_bonus = 0.10 * recovery_score
    else:
        recovery_bonus = 0.05  # Partial credit
    
    return min(1.0, base_score + steps_bonus + recovery_bonus)


# Registry for grader lookup
GRADERS = {
    "quiet-night": quiet_night_grader,
    "morning-rush": morning_rush_grader,
    "flash-sale": flash_sale_grader,
}


def grade(
    task_id: str,
    rewards: List[float],
    observations: List[Dict[str, Any]],
    crashed: bool,
    steps: int,
) -> float:
    """
    Grade an episode using the appropriate task grader.
    
    Args:
        task_id: Task identifier
        rewards: List of rewards from each step
        observations: List of observation dicts from each step
        crashed: Whether the episode ended in a crash
        steps: Total steps completed
        
    Returns:
        Score between 0.0 and 1.0
    """
    grader_fn = GRADERS.get(task_id)
    if grader_fn is None:
        raise ValueError(f"Unknown task: {task_id}")
    
    return grader_fn(rewards, observations, crashed, steps)
