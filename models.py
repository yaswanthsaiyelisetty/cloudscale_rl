# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the CloudScale-RL Environment.

CloudScale-RL simulates cloud auto-scaling decisions where an AI agent must balance
performance (low latency) against cost (number of active servers).
"""

from typing import Literal

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class CloudscaleRlAction(Action):
    """
    Action for the CloudScale-RL environment.
    
    The agent chooses one of three scaling actions each step:
    - scale_up: Add one server to the pool
    - scale_down: Remove one server from the pool  
    - no_op: Keep current server count unchanged
    """

    action: Literal["scale_up", "scale_down", "no_op"] = Field(
        ..., 
        description="Scaling action: 'scale_up', 'scale_down', or 'no_op'"
    )


class CloudscaleRlObservation(Observation):
    """
    Observation from the CloudScale-RL environment.
    
    Provides the agent with full visibility into the current system state
    to make informed scaling decisions.
    """

    # Current system metrics
    cpu_utilization: float = Field(
        default=0.0, 
        ge=0.0, 
        le=1.0,
        description="Average CPU utilization across all servers (0.0-1.0)"
    )
    latency_ms: float = Field(
        default=20.0, 
        ge=0.0,
        description="Current request latency in milliseconds"
    )
    requests_per_second: float = Field(
        default=0.0, 
        ge=0.0,
        description="Current incoming traffic (requests per second)"
    )
    
    # Infrastructure state
    active_servers: int = Field(
        default=1, 
        ge=1,
        description="Number of currently active servers (handling traffic)"
    )
    provisioning_servers: int = Field(
        default=0,
        ge=0,
        description="Number of servers currently booting (incur cost but don't handle traffic)"
    )
    max_servers: int = Field(
        default=50,
        ge=1,
        description="Maximum servers allowed in the pool"
    )
    min_servers: int = Field(
        default=1,
        ge=1,
        description="Minimum servers required (cannot scale below)"
    )
    
    # Cost tracking
    cost_per_step: float = Field(
        default=0.0, 
        ge=0.0,
        description="Cost incurred this step (includes active + provisioning servers)"
    )
    cumulative_cost: float = Field(
        default=0.0, 
        ge=0.0,
        description="Total cost accumulated in this episode"
    )
    
    # SLA tracking
    total_sla_violations: int = Field(
        default=0,
        ge=0,
        description="Number of steps where latency exceeded SLA threshold (500ms)"
    )
    sla_warnings: int = Field(
        default=0,
        ge=0,
        description="Number of steps where latency exceeded warning threshold (200ms)"
    )
    
    # Episode context
    current_step: int = Field(
        default=0, 
        ge=0,
        description="Current step number in the episode"
    )
    max_steps: int = Field(
        default=100,
        ge=1,
        description="Maximum steps before episode ends"
    )
    task_id: str = Field(
        default="quiet-night",
        description="Current task identifier"
    )
    
    # Trend indicator (helps agent predict)
    traffic_trend: Literal["stable", "rising", "falling", "spike"] = Field(
        default="stable",
        description="Recent traffic trend direction"
    )
