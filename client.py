# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CloudScale-RL Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from models import CloudscaleRlAction, CloudscaleRlObservation


class CloudscaleRlEnv(
    EnvClient[CloudscaleRlAction, CloudscaleRlObservation, State]
):
    """
    Client for the CloudScale-RL Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with CloudscaleRlEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(f"Initial latency: {result.observation.latency_ms}ms")
        ...
        ...     # Scale up to handle more traffic
        ...     result = client.step(CloudscaleRlAction(action="scale_up"))
        ...     print(f"Servers: {result.observation.active_servers}")
        ...     print(f"Reward: {result.reward}")

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = CloudscaleRlEnv.from_docker_image("cloudscale_rl-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     for _ in range(100):
        ...         # Agent decides action based on observation
        ...         if result.observation.cpu_utilization > 0.8:
        ...             action = CloudscaleRlAction(action="scale_up")
        ...         else:
        ...             action = CloudscaleRlAction(action="no_op")
        ...         result = client.step(action)
        ...         if result.done:
        ...             break
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: CloudscaleRlAction) -> Dict:
        """
        Convert CloudscaleRlAction to JSON payload for step message.

        Args:
            action: CloudscaleRlAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "action": action.action,
        }

    def _parse_result(self, payload: Dict) -> StepResult[CloudscaleRlObservation]:
        """
        Parse server response into StepResult[CloudscaleRlObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with CloudscaleRlObservation
        """
        obs_data = payload.get("observation", {})
        observation = CloudscaleRlObservation(
            cpu_utilization=obs_data.get("cpu_utilization", 0.0),
            latency_ms=obs_data.get("latency_ms", 20.0),
            requests_per_second=obs_data.get("requests_per_second", 0.0),
            active_servers=obs_data.get("active_servers", 1),
            provisioning_servers=obs_data.get("provisioning_servers", 0),
            max_servers=obs_data.get("max_servers", 50),
            min_servers=obs_data.get("min_servers", 1),
            cost_per_step=obs_data.get("cost_per_step", 0.0),
            cumulative_cost=obs_data.get("cumulative_cost", 0.0),
            total_sla_violations=obs_data.get("total_sla_violations", 0),
            sla_warnings=obs_data.get("sla_warnings", 0),
            current_step=obs_data.get("current_step", 0),
            max_steps=obs_data.get("max_steps", 100),
            task_id=obs_data.get("task_id", "quiet-night"),
            traffic_trend=obs_data.get("traffic_trend", "stable"),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
