#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
CloudScale-RL Inference Script
==============================

MANDATORY STDOUT FORMAT:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>

Environment Variables:
    API_BASE_URL   - The API endpoint for the LLM (default: HF Router)
    MODEL_NAME     - The model identifier (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN       - Your Hugging Face API token
    IMAGE_NAME     - Docker image name for the environment
    CLOUDSCALE_TASK - Task to run: quiet-night, morning-rush, flash-sale (default: all)

Usage:
    python inference.py                    # Run all tasks
    CLOUDSCALE_TASK=flash-sale python inference.py  # Run specific task
"""

import asyncio
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from client import CloudscaleRlEnv
from models import CloudscaleRlAction

# =============================================================================
# CONFIGURATION
# =============================================================================

IMAGE_NAME = os.getenv("IMAGE_NAME", "cloudscale_rl-env:latest")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
# Use smaller model to avoid credit limits (72B → 7B)
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")

# Tasks to run (can be overridden)
CLOUDSCALE_TASK = os.getenv("CLOUDSCALE_TASK", "all")
BENCHMARK_NAME = "cloudscale-rl"

# Inference parameters
MAX_STEPS = 100
TEMPERATURE = 0.3  # Lower temperature for more deterministic scaling decisions
MAX_TOKENS = 50    # We only need a single action word

# Scoring thresholds
SUCCESS_SCORE_THRESHOLD = 0.3  # Minimum score to consider "success"

# All available tasks
ALL_TASKS = ["quiet-night", "morning-rush", "flash-sale"]

# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = textwrap.dedent("""
    You are an AI agent managing cloud server auto-scaling for a web application.
    
    Your goal: Maintain low latency (<200ms) while minimizing server costs.
    
    PHYSICS:
    - Each server handles ~200 requests/second at 100% CPU
    - Latency explodes exponentially when load exceeds capacity
    - Site CRASHES if latency exceeds 500ms (very bad!)
    
    DIGITAL TWIN REALISM:
    - New servers take 2 STEPS to boot (they show as "provisioning")
    - Provisioning servers COST MONEY but don't reduce latency yet!
    - Scale UP EARLY when you see traffic trend "rising" or "spike"
    
    ACTIONS (respond with exactly one):
    - scale_up: Start provisioning a new server (available in 2 steps)
    - scale_down: Remove one ACTIVE server immediately
    - no_op: Keep current server count
    
    DECISION RULES:
    - CPU > 60%: Consider scaling UP (remember 2-step delay!)
    - CPU < 25% and active_servers > 1: Consider scaling DOWN
    - Traffic trend "rising" or "spike": Scale UP proactively NOW
    - Latency > 100ms: DEFINITELY scale UP immediately
    - If already provisioning servers, wait before adding more
    
    Respond with ONLY the action word: scale_up, scale_down, or no_op
""").strip()


# =============================================================================
# LOGGING (Mandatory Format)
# =============================================================================

def log_start(task: str, env: str, model: str) -> None:
    """Log episode start in mandatory format."""
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    """Log step result in mandatory format."""
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    """Log episode end in mandatory format."""
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# =============================================================================
# LLM INTERACTION
# =============================================================================

def build_user_prompt(obs) -> str:
    """Build the user prompt from observation, including Digital Twin features."""
    # Build provisioning status
    provisioning_info = ""
    if obs.provisioning_servers > 0:
        provisioning_info = f"\n        - Provisioning servers: {obs.provisioning_servers} (booting, not yet active)"
    
    # Build SLA status
    sla_info = ""
    if obs.total_sla_violations > 0 or obs.sla_warnings > 0:
        sla_info = f"\n        - SLA warnings: {obs.sla_warnings}, SLA violations: {obs.total_sla_violations}"
    
    return textwrap.dedent(f"""
        CURRENT STATE:
        - Step: {obs.current_step} / {obs.max_steps}
        - Requests/sec: {obs.requests_per_second:.0f}
        - Active servers: {obs.active_servers} (min={obs.min_servers}, max={obs.max_servers}){provisioning_info}
        - CPU utilization: {obs.cpu_utilization * 100:.1f}%
        - Latency: {obs.latency_ms:.1f}ms (crash at 500ms)
        - Traffic trend: {obs.traffic_trend}
        - Cost this step: ${obs.cost_per_step:.2f}
        - Cumulative cost: ${obs.cumulative_cost:.2f}{sla_info}
        
        NOTE: New servers take 2 steps to boot. Plan ahead!
        
        What action should I take? (scale_up / scale_down / no_op)
    """).strip()


def parse_action(response: str) -> str:
    """Parse LLM response into valid action."""
    response_lower = response.lower().strip()
    
    # Direct match
    if "scale_up" in response_lower:
        return "scale_up"
    elif "scale_down" in response_lower:
        return "scale_down"
    elif "no_op" in response_lower or "noop" in response_lower:
        return "no_op"
    
    # Fallback: look for keywords
    if "up" in response_lower or "add" in response_lower or "increase" in response_lower:
        return "scale_up"
    elif "down" in response_lower or "remove" in response_lower or "decrease" in response_lower:
        return "scale_down"
    
    # Default to no_op
    return "no_op"


def get_model_action(client: OpenAI, obs) -> str:
    """Query the LLM for the next action."""
    user_prompt = build_user_prompt(obs)
    
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return parse_action(text)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Fallback heuristic if LLM fails (considers warm-up delay)
        provisioning = getattr(obs, 'provisioning_servers', 0)
        
        # If already provisioning servers, be conservative about adding more
        if provisioning >= 2:
            return "no_op"
        
        if obs.cpu_utilization > 0.6 or obs.latency_ms > 100:
            return "scale_up"
        elif obs.cpu_utilization < 0.25 and obs.active_servers > 1:
            return "scale_down"
        return "no_op"


# =============================================================================
# GRADER FUNCTIONS
# =============================================================================

def compute_score(
    total_reward: float,
    steps_completed: int,
    crashed: bool,
    task_id: str,
) -> float:
    """
    Compute normalized score (0.0 to 1.0) for grading.
    
    Different tasks have different scoring rubrics:
    - quiet-night: Emphasizes cost efficiency
    - morning-rush: Emphasizes survival and scaling
    - flash-sale: Emphasizes survival (no crash)
    """
    # Theoretical bounds (approximate)
    # Best case: ~0.9 reward/step (1.0 uptime - 0.1 cost with 1 server)
    # Worst case: -20 (immediate crash)
    
    max_possible = steps_completed * 0.9
    min_possible = -20.0
    
    if max_possible <= min_possible:
        return 0.5
    
    # Normalize
    normalized = (total_reward - min_possible) / (max_possible - min_possible)
    score = max(0.0, min(1.0, normalized))
    
    # Crash penalty: reduce by 50%
    if crashed:
        score *= 0.5
    
    # Task-specific adjustments
    if task_id == "flash-sale":
        # Survival is paramount - bonus for not crashing
        if not crashed:
            score = min(1.0, score * 1.2)
    elif task_id == "quiet-night":
        # Cost efficiency matters more - no adjustment needed
        pass
    
    return score


# =============================================================================
# MAIN EPISODE LOOP
# =============================================================================

async def run_episode(env: CloudscaleRlEnv, task_id: str, llm_client: OpenAI) -> dict:
    """Run a single episode and return results."""
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    crashed = False
    
    log_start(task=task_id, env=BENCHMARK_NAME, model=MODEL_NAME)
    
    try:
        # Reset environment with task
        result = await env.reset()
        obs = result.observation
        
        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break
            
            # Get action from LLM
            action_str = get_model_action(llm_client, obs)
            
            # Execute action
            result = await env.step(CloudscaleRlAction(action=action_str))
            obs = result.observation
            
            reward = result.reward or 0.0
            done = result.done
            error = obs.metadata.get("error") if obs.metadata else None
            
            rewards.append(reward)
            steps_taken = step
            
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)
            
            if done:
                crashed = obs.metadata.get("crash", False) if obs.metadata else False
                break
        
        # Calculate score
        total_reward = sum(rewards)
        score = compute_score(total_reward, steps_taken, crashed, task_id)
        success = score >= SUCCESS_SCORE_THRESHOLD and not crashed
        
    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        crashed = True
        success = False
    
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
    
    return {
        "task_id": task_id,
        "success": success,
        "steps": steps_taken,
        "score": score,
        "rewards": rewards,
        "crashed": crashed,
    }


async def main() -> None:
    """Main entry point: run all tasks and report scores."""
    # Initialize OpenAI client pointing to HF Router
    llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    
    # Determine which tasks to run
    if CLOUDSCALE_TASK == "all":
        tasks_to_run = ALL_TASKS
    else:
        tasks_to_run = [CLOUDSCALE_TASK]
    
    results = []
    
    # Connect to environment (Docker or URL)
    env_url = os.getenv("CLOUDSCALE_URL")
    
    for task_id in tasks_to_run:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'='*60}", flush=True)
        
        try:
            if env_url:
                # Connect to existing server
                env = CloudscaleRlEnv(base_url=env_url)
            else:
                # Start from Docker image
                env = await CloudscaleRlEnv.from_docker_image(IMAGE_NAME)
            
            result = await run_episode(env, task_id, llm_client)
            results.append(result)
            
        except Exception as e:
            print(f"[DEBUG] Failed to run task {task_id}: {e}", flush=True)
            results.append({
                "task_id": task_id,
                "success": False,
                "steps": 0,
                "score": 0.0,
                "rewards": [],
                "crashed": True,
            })
        
        finally:
            try:
                await env.close()
            except Exception as e:
                print(f"[DEBUG] env.close() error: {e}", flush=True)
    
    # Summary
    print(f"\n{'='*60}", flush=True)
    print("FINAL RESULTS", flush=True)
    print(f"{'='*60}", flush=True)
    
    for r in results:
        status = "✓ PASS" if r["success"] else "✗ FAIL"
        crash_note = " (CRASHED)" if r["crashed"] else ""
        print(f"  {r['task_id']}: score={r['score']:.3f} steps={r['steps']} {status}{crash_note}", flush=True)
    
    avg_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    print(f"\n  Average Score: {avg_score:.3f}", flush=True)
    
    all_success = all(r["success"] for r in results)
    print(f"  Overall: {'PASS' if all_success else 'FAIL'}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
