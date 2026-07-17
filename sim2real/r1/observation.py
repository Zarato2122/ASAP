"""ASAP-compatible 425-dimensional R1 motion-tracking observations."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

from .config import R1DeploymentConfig, ensure_vector


ACTOR_FIELD_ORDER = (
    "actions",
    "base_ang_vel",
    "dof_pos",
    "dof_vel",
    "history_actor",
    "projected_gravity",
    "ref_motion_phase",
)

HISTORY_FIELD_ORDER = (
    "actions",
    "base_ang_vel",
    "dof_pos",
    "dof_vel",
    "projected_gravity",
    "ref_motion_phase",
)


def quat_rotate_inverse_wxyz(
    quaternion_wxyz: Sequence[float], vector: Sequence[float]
) -> np.ndarray:
    quaternion = ensure_vector("quaternion_wxyz", quaternion_wxyz, 4)
    vector_array = ensure_vector("vector", vector, 3)
    norm = np.linalg.norm(quaternion)
    if norm < 1e-8:
        raise ValueError("quaternion_wxyz has near-zero norm")
    quaternion = quaternion / norm
    scalar = quaternion[0]
    xyz = quaternion[1:]
    return (
        vector_array * (2.0 * scalar * scalar - 1.0)
        - 2.0 * scalar * np.cross(xyz, vector_array)
        + 2.0 * xyz * np.dot(xyz, vector_array)
    )


class R1ObservationBuilder:
    """Reproduces HumanoidVerse's sorted actor/history observation contract."""

    def __init__(self, config: R1DeploymentConfig):
        self.config = config
        self._field_dims = {
            "actions": config.action_dim,
            "base_ang_vel": 3,
            "dof_pos": config.num_joints,
            "dof_vel": config.num_joints,
            "projected_gravity": 3,
            "ref_motion_phase": 1,
        }
        self._history: Dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self._history = {
            key: np.zeros(
                (self.config.history_length, self._field_dims[key]), dtype=np.float64
            )
            for key in HISTORY_FIELD_ORDER
        }

    def phase_for_step(
        self,
        step_index: int,
        motion_length_s: float,
        motion_start_time_s: float = 0.0,
    ) -> float:
        if step_index < 0:
            raise ValueError("step_index must be non-negative")
        if not np.isfinite(motion_length_s) or motion_length_s <= 0.0:
            raise ValueError("motion_length_s must be finite and positive")
        return (
            (step_index + 1) * self.config.policy_dt + motion_start_time_s
        ) / motion_length_s

    def build(
        self,
        *,
        quaternion_wxyz: Sequence[float],
        base_ang_vel: Sequence[float],
        dof_pos: Sequence[float],
        dof_vel: Sequence[float],
        previous_action: Sequence[float],
        phase: float,
    ) -> np.ndarray:
        if not np.isfinite(phase):
            raise ValueError("phase must be finite")

        fields: Dict[str, np.ndarray] = {
            "actions": ensure_vector(
                "previous_action", previous_action, self.config.action_dim
            )
            * self.config.obs_scales["actions"],
            "base_ang_vel": ensure_vector("base_ang_vel", base_ang_vel, 3)
            * self.config.obs_scales["base_ang_vel"],
            "dof_pos": (
                ensure_vector("dof_pos", dof_pos, self.config.num_joints)
                - self.config.default_q
            )
            * self.config.obs_scales["dof_pos"],
            "dof_vel": ensure_vector("dof_vel", dof_vel, self.config.num_joints)
            * self.config.obs_scales["dof_vel"],
            "projected_gravity": quat_rotate_inverse_wxyz(
                quaternion_wxyz, (0.0, 0.0, -1.0)
            )
            * self.config.obs_scales["projected_gravity"],
            "ref_motion_phase": np.asarray(
                [phase * self.config.obs_scales["ref_motion_phase"]],
                dtype=np.float64,
            ),
        }

        history_actor = np.concatenate(
            [self._history[key].reshape(-1) for key in HISTORY_FIELD_ORDER]
        )
        actor_fields: Mapping[str, np.ndarray] = {
            **fields,
            "history_actor": history_actor,
        }
        observation = np.concatenate([actor_fields[key] for key in ACTOR_FIELD_ORDER])
        if observation.shape != (self.config.observation_dim,):
            raise RuntimeError(
                f"Observation has shape {observation.shape}, expected "
                f"({self.config.observation_dim},)"
            )
        if not np.all(np.isfinite(observation)):
            raise ValueError("Observation contains non-finite values")

        for key in HISTORY_FIELD_ORDER:
            self._history[key][1:] = self._history[key][:-1].copy()
            self._history[key][0] = fields[key]

        return observation.astype(np.float32, copy=False)[None, :]

    def history_snapshot(self) -> Dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self._history.items()}
