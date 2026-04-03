# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
CloudScale-RL Environment Implementation.

A high-fidelity reinforcement learning environment that simulates cloud auto-scaling
decisions. The agent must balance performance (low latency) against cost (server count)
while handling variable traffic patterns.

Physics Model:
    Latency = BASE_LATENCY + (RPS / (ActiveServers * CAPACITY_PER_SERVER))^4
    
    When load exceeds capacity, latency explodes exponentially toward the crash threshold.
"""

import random
import sys
from pathlib import Path
from typing import List, Literal, Optional, Tuple
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

# Add parent directory to path for local execution
_parent = Path(__file__).resolve().parent.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from models import CloudscaleRlAction, CloudscaleRlObservation


# =============================================================================
# PHYSICS CONSTANTS (The "Secret Formula")
# =============================================================================

BASE_LATENCY_MS = 20.0          # Unavoidable network floor
CAPACITY_PER_SERVER = 200.0     # RPS each server can handle at 100% utilization
CRASH_THRESHOLD_MS = 500.0      # Latency above this = site down
WARNING_THRESHOLD_MS = 200.0    # Latency above this = degraded performance
CAUTION_THRESHOLD_MS = 100.0    # Latency above this = slight concern

MIN_SERVERS = 1                 # Cannot scale below this
MAX_SERVERS = 50                # Cannot scale above this
COST_PER_SERVER_PER_STEP = 0.1  # Financial cost per server per step (incl. provisioning)

MAX_STEPS_DEFAULT = 100         # Default episode length

# Server warm-up (Digital Twin realism)
SERVER_WARMUP_STEPS = 2         # Steps for a server to go from "provisioning" to "active"

# Reward weights
REWARD_UPTIME_BONUS = 1.0       # Reward for latency < 100ms (optimal)
REWARD_CAUTION_BONUS = 0.7      # Reward for latency 100-200ms (acceptable)
REWARD_COST_PENALTY = 0.1       # Per-server cost penalty
REWARD_JITTER_PENALTY = 0.5     # Penalty for oscillating (up->down or down->up)
REWARD_OVERPROVISIONED = 0.05   # Extra penalty per excess server beyond needed
REWARD_CRASH_PENALTY = 20.0     # Terminal penalty for site crash


# =============================================================================
# TRAFFIC PATTERNS
# =============================================================================

class TrafficPattern:
    """Base class for traffic generation patterns."""
    
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        
    def get_rps(self, step: int) -> Tuple[float, Literal["stable", "rising", "falling", "spike"]]:
        """Return (requests_per_second, trend) for the given step."""
        raise NotImplementedError


class QuietNightPattern(TrafficPattern):
    """Easy: Stable low traffic. Test cost optimization."""
    
    def get_rps(self, step: int) -> Tuple[float, Literal["stable", "rising", "falling", "spike"]]:
        # Flat 100 RPS with minor noise (±10%)
        base = 100.0
        noise = self.rng.uniform(-10, 10)
        return base + noise, "stable"


class MorningRushPattern(TrafficPattern):
    """Medium: Linear traffic increase. Test predictive scaling."""
    
    def get_rps(self, step: int) -> Tuple[float, Literal["stable", "rising", "falling", "spike"]]:
        # Starts at 100 RPS, increases by 50 RPS every step
        # By step 50, reaches 2600 RPS (requires ~13 servers)
        base = 100.0 + (step * 50.0)
        noise = self.rng.uniform(-20, 20)
        return base + noise, "rising"


class FlashSalePattern(TrafficPattern):
    """Hard: Sudden traffic spikes. Test rapid response and recovery."""
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        # Pre-generate spike schedule for determinism
        # Spikes occur at steps: 10, 25, 40, 60, 80 (predictable for grading)
        self.spike_steps = {10, 25, 40, 60, 80}
        self.spike_magnitude = 4000.0  # +4000 RPS during spike
        self.spike_duration = 3        # Spike lasts 3 steps
        
    def get_rps(self, step: int) -> Tuple[float, Literal["stable", "rising", "falling", "spike"]]:
        base = 200.0  # Higher baseline for flash sale
        
        # Check if we're in a spike window
        in_spike = any(
            spike_start <= step < spike_start + self.spike_duration
            for spike_start in self.spike_steps
        )
        
        if in_spike:
            noise = self.rng.uniform(-200, 200)
            return base + self.spike_magnitude + noise, "spike"
        else:
            noise = self.rng.uniform(-30, 30)
            # Detect if spike is coming soon
            spike_coming = any(
                0 < (spike_start - step) <= 2
                for spike_start in self.spike_steps
            )
            trend = "rising" if spike_coming else "stable"
            return base + noise, trend


TRAFFIC_PATTERNS = {
    "quiet-night": QuietNightPattern,
    "morning-rush": MorningRushPattern,
    "flash-sale": FlashSalePattern,
}


# =============================================================================
# ENVIRONMENT IMPLEMENTATION
# =============================================================================

class CloudscaleRlEnvironment(Environment):
    """
    CloudScale-RL: A cloud auto-scaling reinforcement learning environment.
    
    The agent controls server scaling to balance performance vs cost:
    - Too few servers → high latency → crash (site down)
    - Too many servers → wasted money
    
    Physics:
        Latency = 20ms + (RPS / (Servers * 200))^4
        
    Actions:
        - scale_up: Add one server
        - scale_down: Remove one server (min 1)
        - no_op: No change
        
    Observations:
        - CPU utilization, latency, RPS, server count, costs, trends
        
    Rewards:
        - +1.0 for latency < 200ms (uptime bonus)
        - Linear decay 1.0→0.0 as latency goes 200ms→500ms
        - -0.1 per active server (cost penalty)
        - -0.5 for oscillation (jitter penalty)
        - -20.0 for crash (terminal)
    
    Tasks:
        - quiet-night: Stable low traffic (cost optimization)
        - morning-rush: Linear traffic increase (predictive scaling)
        - flash-sale: Sudden spikes (rapid response)
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_id: str = "quiet-night", max_steps: int = MAX_STEPS_DEFAULT, seed: int = 42):
        """
        Initialize the CloudScale-RL environment.
        
        Args:
            task_id: One of 'quiet-night', 'morning-rush', 'flash-sale'
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self._task_id = task_id
        self._max_steps = max_steps
        self._seed = seed
        
        # Initialize state
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._active_servers = 1
        self._cumulative_cost = 0.0
        self._action_history: List[str] = []
        self._traffic_pattern: Optional[TrafficPattern] = None
        self._current_rps = 0.0
        self._current_trend: Literal["stable", "rising", "falling", "spike"] = "stable"
        
        # Digital Twin: Server warm-up tracking
        # Each entry is (num_servers, steps_remaining) - servers become active when steps_remaining hits 0
        self._provisioning_queue: List[Tuple[int, int]] = []
        
        # SLA tracking
        self._total_sla_violations = 0  # Count of steps where latency >= 500ms
        self._sla_warnings = 0          # Count of steps where latency >= 200ms
        
    def _calculate_latency(self, rps: float, servers: int) -> float:
        """
        Calculate latency using the physics formula.
        
        Latency = BASE_LATENCY + (RPS / (Servers * CAPACITY_PER_SERVER))^4
        """
        total_capacity = servers * CAPACITY_PER_SERVER
        if total_capacity <= 0:
            return CRASH_THRESHOLD_MS + 100  # Instant crash
            
        load_ratio = rps / total_capacity
        # The ^4 exponent makes latency explode when load > 1.0
        latency = BASE_LATENCY_MS + (load_ratio ** 4) * 100
        return min(latency, CRASH_THRESHOLD_MS + 100)  # Cap for numerical stability
    
    def _calculate_cpu(self, rps: float, servers: int) -> float:
        """Calculate CPU utilization (0.0 to 1.0)."""
        total_capacity = servers * CAPACITY_PER_SERVER
        if total_capacity <= 0:
            return 1.0
        return min(1.0, rps / total_capacity)
    
    def _get_provisioning_count(self) -> int:
        """Get total number of servers currently in provisioning state."""
        return sum(count for count, _ in self._provisioning_queue)
    
    def _process_provisioning_queue(self) -> int:
        """
        Advance the provisioning queue by one step.
        
        Returns:
            Number of servers that became active this step
        """
        new_active = 0
        updated_queue: List[Tuple[int, int]] = []
        
        for count, steps_remaining in self._provisioning_queue:
            if steps_remaining <= 1:
                # Servers are ready - activate them
                new_active += count
            else:
                # Still provisioning - decrement timer
                updated_queue.append((count, steps_remaining - 1))
        
        self._provisioning_queue = updated_queue
        return new_active
    
    def _calculate_reward(self, latency: float, servers: int, action: str, rps: float) -> float:
        """
        Calculate the dense reward signal with partial progress.
        
        Components:
        1. Uptime bonus: Tiered based on latency
           - < 100ms: +1.0 (optimal)
           - 100-200ms: +0.7 (acceptable)
           - 200-500ms: Linear decay 0.7→0.0
           - >= 500ms: 0.0 (crash)
        2. Cost penalty: -0.1 per server
        3. Over-provisioning penalty: Extra cost if way more servers than needed
        4. Jitter penalty: -0.5 for oscillation (up→down or down→up)
        """
        reward = 0.0
        
        # 1. Uptime/Performance component (tiered for partial progress)
        if latency < CAUTION_THRESHOLD_MS:
            # Optimal performance
            reward += REWARD_UPTIME_BONUS
        elif latency < WARNING_THRESHOLD_MS:
            # Acceptable but not optimal
            reward += REWARD_CAUTION_BONUS
        elif latency < CRASH_THRESHOLD_MS:
            # Degraded - linear decay from 0.7 to 0.0
            progress = (latency - WARNING_THRESHOLD_MS) / (CRASH_THRESHOLD_MS - WARNING_THRESHOLD_MS)
            reward += REWARD_CAUTION_BONUS * (1.0 - progress)
        # else: latency >= CRASH_THRESHOLD → no uptime bonus (crash handled separately)
        
        # 2. Cost penalty (base)
        reward -= REWARD_COST_PENALTY * servers
        
        # 3. Over-provisioning penalty (extra servers beyond what's needed)
        servers_needed = max(1, int(rps / CAPACITY_PER_SERVER) + 1)
        excess_servers = max(0, servers - servers_needed - 1)  # Allow 1 buffer
        reward -= REWARD_OVERPROVISIONED * excess_servers
        
        # 4. Jitter penalty (oscillation detection)
        if len(self._action_history) >= 2:
            prev_action = self._action_history[-1]
            # Penalize oscillation: scale_up followed by scale_down or vice versa
            is_oscillation = (
                (action == "scale_up" and prev_action == "scale_down") or
                (action == "scale_down" and prev_action == "scale_up")
            )
            if is_oscillation:
                reward -= REWARD_JITTER_PENALTY
        
        return reward

    def reset(self, task_id: Optional[str] = None, seed: Optional[int] = None) -> CloudscaleRlObservation:
        """
        Reset the environment to initial state.
        
        Args:
            task_id: Override the task (optional)
            seed: Override the random seed (optional)
            
        Returns:
            Initial observation
        """
        if task_id is not None:
            self._task_id = task_id
        if seed is not None:
            self._seed = seed
            
        # Reset state
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._active_servers = 1  # Start with minimum servers
        self._cumulative_cost = 0.0
        self._action_history = []
        
        # Reset Digital Twin state
        self._provisioning_queue = []  # No servers in provisioning
        self._total_sla_violations = 0
        self._sla_warnings = 0
        
        # Initialize traffic pattern
        pattern_class = TRAFFIC_PATTERNS.get(self._task_id, QuietNightPattern)
        self._traffic_pattern = pattern_class(seed=self._seed)
        
        # Get initial traffic
        self._current_rps, self._current_trend = self._traffic_pattern.get_rps(0)
        
        # Calculate initial metrics
        latency = self._calculate_latency(self._current_rps, self._active_servers)
        cpu = self._calculate_cpu(self._current_rps, self._active_servers)
        
        return CloudscaleRlObservation(
            cpu_utilization=cpu,
            latency_ms=latency,
            requests_per_second=self._current_rps,
            active_servers=self._active_servers,
            provisioning_servers=0,
            max_servers=MAX_SERVERS,
            min_servers=MIN_SERVERS,
            cost_per_step=0.0,
            cumulative_cost=0.0,
            total_sla_violations=0,
            sla_warnings=0,
            current_step=0,
            max_steps=self._max_steps,
            task_id=self._task_id,
            traffic_trend=self._current_trend,
            done=False,
            reward=0.0,
            metadata={
                "episode_id": self._state.episode_id,
                "crash": False,
                "message": f"CloudScale-RL ready. Task: {self._task_id}",
            },
        )

    def step(self, action: CloudscaleRlAction) -> CloudscaleRlObservation:
        """
        Execute one step in the environment.
        
        Digital Twin features:
        - Server warm-up: new servers take SERVER_WARMUP_STEPS to become active
        - SLA tracking: count violations (>=500ms) and warnings (>=200ms)
        
        Args:
            action: CloudscaleRlAction with scaling decision
            
        Returns:
            Observation with new state, reward, and done flag
        """
        self._state.step_count += 1
        step = self._state.step_count
        
        # Record action for jitter detection
        action_str = action.action
        
        # Process provisioning queue FIRST (servers that started warming up earlier)
        newly_active = self._process_provisioning_queue()
        self._active_servers = min(self._active_servers + newly_active, MAX_SERVERS)
        
        # Apply scaling action
        total_servers = self._active_servers + self._get_provisioning_count()
        
        if action_str == "scale_up":
            if total_servers < MAX_SERVERS:
                # Add server to provisioning queue (not immediately active)
                self._provisioning_queue.append((1, SERVER_WARMUP_STEPS))
        elif action_str == "scale_down":
            # Scale down is immediate (terminate active server)
            self._active_servers = max(self._active_servers - 1, MIN_SERVERS)
        # no_op: do nothing
        
        # Get traffic for this step
        self._current_rps, self._current_trend = self._traffic_pattern.get_rps(step)
        
        # Calculate metrics (only ACTIVE servers reduce latency, not provisioning)
        latency = self._calculate_latency(self._current_rps, self._active_servers)
        cpu = self._calculate_cpu(self._current_rps, self._active_servers)
        
        # Calculate costs (both active AND provisioning servers incur cost!)
        provisioning_count = self._get_provisioning_count()
        total_billable = self._active_servers + provisioning_count
        cost_this_step = COST_PER_SERVER_PER_STEP * total_billable
        self._cumulative_cost += cost_this_step
        
        # SLA tracking
        if latency >= CRASH_THRESHOLD_MS:
            self._total_sla_violations += 1
        if latency >= WARNING_THRESHOLD_MS:
            self._sla_warnings += 1
        
        # Check for crash
        crashed = latency >= CRASH_THRESHOLD_MS
        
        # Calculate reward (based on active servers only for fairness)
        if crashed:
            reward = -REWARD_CRASH_PENALTY
        else:
            reward = self._calculate_reward(latency, self._active_servers, action_str, self._current_rps)
        
        # Record action after reward calculation (so we can detect jitter)
        self._action_history.append(action_str)
        
        # Check episode termination
        done = crashed or (step >= self._max_steps)
        
        return CloudscaleRlObservation(
            cpu_utilization=cpu,
            latency_ms=latency,
            requests_per_second=self._current_rps,
            active_servers=self._active_servers,
            provisioning_servers=provisioning_count,
            max_servers=MAX_SERVERS,
            min_servers=MIN_SERVERS,
            cost_per_step=cost_this_step,
            cumulative_cost=self._cumulative_cost,
            total_sla_violations=self._total_sla_violations,
            sla_warnings=self._sla_warnings,
            current_step=step,
            max_steps=self._max_steps,
            task_id=self._task_id,
            traffic_trend=self._current_trend,
            done=done,
            reward=reward,
            metadata={
                "episode_id": self._state.episode_id,
                "crash": crashed,
                "action_taken": action_str,
                "message": "CRASH! Site down!" if crashed else f"Step {step} complete",
            },
        )

    @property
    def state(self) -> State:
        """Get the current environment state."""
        return self._state
    
    # =========================================================================
    # GRADER FUNCTIONS (for evaluation)
    # =========================================================================
    
    def compute_score(
        self,
        total_reward: float,
        steps_completed: int,
        crashed: bool,
        cumulative_cost: float,
    ) -> float:
        """
        Compute normalized score (0.0 to 1.0) for grading.
        
        Score formula:
        - Base: normalized cumulative reward
        - Bonus: survival bonus if no crash
        - Penalty: crash penalty
        
        Returns:
            Score between 0.0 and 1.0
        """
        # Theoretical max reward per step (1.0 uptime - 0.1*1 server = 0.9)
        # Theoretical min reward per step (-0.1*50 servers = -5.0, or -20 crash)
        max_possible = steps_completed * 0.9  # Best case: 1 server, always up
        min_possible = -REWARD_CRASH_PENALTY  # Worst case: immediate crash
        
        if max_possible <= min_possible:
            return 0.5  # Edge case
        
        # Normalize reward to 0-1 range
        normalized = (total_reward - min_possible) / (max_possible - min_possible)
        
        # Clamp to valid range
        score = max(0.0, min(1.0, normalized))
        
        # Apply crash penalty (reduce score by 50% if crashed)
        if crashed:
            score *= 0.5
            
        return score


# =============================================================================
# STANDALONE TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CloudScale-RL Environment Test")
    print("=" * 60)
    
    for task_id in ["quiet-night", "morning-rush", "flash-sale"]:
        print(f"\n--- Testing: {task_id} ---")
        env = CloudscaleRlEnvironment(task_id=task_id, max_steps=20, seed=42)
        
        obs = env.reset()
        print(f"Initial: RPS={obs.requests_per_second:.0f}, Latency={obs.latency_ms:.1f}ms, Servers={obs.active_servers}")
        
        total_reward = 0.0
        crashed = False
        
        for step in range(20):
            # Simple heuristic: scale up if CPU > 80%, scale down if CPU < 30%
            if obs.cpu_utilization > 0.8:
                action = CloudscaleRlAction(action="scale_up")
            elif obs.cpu_utilization < 0.3 and obs.active_servers > 1:
                action = CloudscaleRlAction(action="scale_down")
            else:
                action = CloudscaleRlAction(action="no_op")
            
            obs = env.step(action)
            total_reward += obs.reward
            
            if obs.done:
                crashed = obs.metadata.get("crash", False)
                break
        
        score = env.compute_score(total_reward, obs.current_step, crashed, obs.cumulative_cost)
        print(f"Final: Steps={obs.current_step}, Reward={total_reward:.2f}, Score={score:.3f}, Crashed={crashed}")
