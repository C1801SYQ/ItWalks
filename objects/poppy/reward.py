"""Custom bipedal walking reward for Poppy.

Encourages smooth, upright, straight-ahead bipedal walking along +X while
penalizing 50 Hz bang-bang action jitter, yaw drift, and wild upper-body flailing.
"""

from __future__ import annotations

import numpy as np

from itwalks.rewards import RewardContext

TARGET_FORWARD_VEL = 0.80  # m/s cap so PPO optimizes balanced walking, not falling sprints
MIN_COM_Z = 0.34           # meters (standing CoM is ~0.49 m)
MIN_UPRIGHT = 0.60         # cos(~53 deg) max torso tilt before episode terminates


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Compute bipedal walking reward and fall termination for Poppy."""
    com_z = float(ctx.pos[2])
    fallen = bool(com_z < MIN_COM_Z or ctx.upright < MIN_UPRIGHT)

    # 1. Capped forward velocity: linear reward up to TARGET_FORWARD_VEL, slight penalty above.
    capped_vel = min(ctx.forward_vel, TARGET_FORWARD_VEL)
    overspeed = max(0.0, ctx.forward_vel - TARGET_FORWARD_VEL)
    vel_reward = 2.5 * capped_vel - 0.5 * overspeed

    # 2. Survival + vertical posture + straight heading along +X.
    alive_reward = 0.0 if fallen else 1.0
    upright_reward = 0.8 * max(0.0, ctx.upright)
    heading_reward = 0.4 * max(0.0, ctx.heading_cos)

    # 3. Smoothness & energy penalties (eliminates 50 Hz bang-bang jitter & arm windmilling).
    action_delta = ctx.action - ctx.prev_action
    action_rate_cost = 0.025 * float(np.sum(np.square(action_delta)))
    ctrl_cost = 0.008 * float(np.sum(np.square(ctx.action)))
    # Actuators 0..14 are head, arms, and spine; 15..24 are the two legs.
    upper_body_cost = 0.015 * float(np.sum(np.square(ctx.action[:15])))
    lateral_cost = 0.15 * abs(float(ctx.pos[1]))

    reward = float(
        vel_reward
        + alive_reward
        + upright_reward
        + heading_reward
        - action_rate_cost
        - ctrl_cost
        - upper_body_cost
        - lateral_cost
    )
    extra = {
        "upright": ctx.upright,
        "heading_cos": ctx.heading_cos,
        "com_z": com_z,
    }
    return reward, fallen, extra
