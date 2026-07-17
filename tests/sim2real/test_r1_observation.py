import unittest

import numpy as np

from sim2real.r1.observation import R1ObservationBuilder, quat_rotate_inverse_wxyz
from tests.sim2real.common import load_config


class R1ObservationTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(motion_length_s=5.0)
        self.builder = R1ObservationBuilder(self.config)

    def _scaled_fields(self, action, ang_vel, q, dq, quaternion, phase):
        return {
            "actions": np.asarray(action) * self.config.obs_scales["actions"],
            "base_ang_vel": np.asarray(ang_vel)
            * self.config.obs_scales["base_ang_vel"],
            "dof_pos": (np.asarray(q) - self.config.default_q)
            * self.config.obs_scales["dof_pos"],
            "dof_vel": np.asarray(dq) * self.config.obs_scales["dof_vel"],
            "projected_gravity": quat_rotate_inverse_wxyz(
                quaternion, [0.0, 0.0, -1.0]
            ),
            "ref_motion_phase": np.asarray([phase]),
        }

    def test_first_observation_has_training_order_and_zero_history(self):
        action = np.linspace(-1.0, 1.0, 26)
        ang_vel = np.asarray([0.4, -0.8, 1.2])
        q = self.config.default_q + np.linspace(-0.1, 0.1, 26)
        dq = np.linspace(-2.0, 2.0, 26)
        quaternion = np.asarray([1.0, 0.0, 0.0, 0.0])
        phase = 0.25
        observation = self.builder.build(
            quaternion_wxyz=quaternion,
            base_ang_vel=ang_vel,
            dof_pos=q,
            dof_vel=dq,
            previous_action=action,
            phase=phase,
        )[0]
        fields = self._scaled_fields(action, ang_vel, q, dq, quaternion, phase)
        expected = np.concatenate(
            [
                fields["actions"],
                fields["base_ang_vel"],
                fields["dof_pos"],
                fields["dof_vel"],
                np.zeros(340),
                fields["projected_gravity"],
                fields["ref_motion_phase"],
            ]
        ).astype(np.float32)
        self.assertEqual(observation.shape, (425,))
        np.testing.assert_allclose(observation, expected, rtol=1e-6, atol=1e-7)

    def test_second_observation_contains_first_frame_as_latest_history(self):
        action = np.linspace(-0.5, 0.5, 26)
        ang_vel = np.asarray([0.1, 0.2, 0.3])
        q = self.config.default_q + 0.01
        dq = np.full(26, 0.4)
        quaternion = np.asarray([1.0, 0.0, 0.0, 0.0])
        phase = 0.1
        self.builder.build(
            quaternion_wxyz=quaternion,
            base_ang_vel=ang_vel,
            dof_pos=q,
            dof_vel=dq,
            previous_action=action,
            phase=phase,
        )
        second = self.builder.build(
            quaternion_wxyz=quaternion,
            base_ang_vel=np.zeros(3),
            dof_pos=self.config.default_q,
            dof_vel=np.zeros(26),
            previous_action=np.zeros(26),
            phase=0.2,
        )[0]
        fields = self._scaled_fields(action, ang_vel, q, dq, quaternion, phase)
        expected_history = np.concatenate(
            [
                np.concatenate([fields[key], np.zeros(fields[key].size * 3)])
                for key in (
                    "actions",
                    "base_ang_vel",
                    "dof_pos",
                    "dof_vel",
                    "projected_gravity",
                    "ref_motion_phase",
                )
            ]
        )
        np.testing.assert_allclose(second[81:421], expected_history, atol=1e-7)

    def test_wxyz_inverse_rotation(self):
        half_sqrt = np.sqrt(0.5)
        gravity = quat_rotate_inverse_wxyz(
            [half_sqrt, half_sqrt, 0.0, 0.0], [0.0, 0.0, -1.0]
        )
        np.testing.assert_allclose(gravity, [0.0, -1.0, 0.0], atol=1e-7)

    def test_phase_matches_training_next_frame_convention(self):
        self.assertAlmostEqual(self.builder.phase_for_step(0, 5.0), 0.004)
        self.assertAlmostEqual(self.builder.phase_for_step(9, 5.0), 0.04)


if __name__ == "__main__":
    unittest.main()
