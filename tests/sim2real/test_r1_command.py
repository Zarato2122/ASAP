import unittest

import numpy as np

from sim2real.r1.command import (
    R1CommandEncoder,
    R1TargetBuffer,
    StaleTargetError,
)
from tests.sim2real.common import FakeLowCommand, load_config


class R1CommandTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.encoder = R1CommandEncoder(self.config)

    def test_policy_command_uses_only_controlled_slots(self):
        low_cmd = FakeLowCommand()
        target_buffer = R1TargetBuffer(self.config, clock=lambda: 1.0)
        target = target_buffer.update(self.config.default_q, generated_at=1.0)
        clipped_q = self.encoder.encode_policy(low_cmd, target, mode_machine=7)

        np.testing.assert_allclose(clipped_q, self.config.default_q)
        self.assertEqual(low_cmd.mode_pr, 0)
        self.assertEqual(low_cmd.mode_machine, 7)
        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor = low_cmd.motor_cmd[dds_index]
            self.assertEqual(motor.mode, 1)
            self.assertAlmostEqual(motor.q, self.config.default_q[policy_index])
            self.assertAlmostEqual(motor.kp, self.config.joint_kp[policy_index])
            self.assertAlmostEqual(motor.kd, self.config.joint_kd[policy_index])
        self.assertAlmostEqual(low_cmd.motor_cmd[29].kp, 50.0)
        self.assertAlmostEqual(low_cmd.motor_cmd[30].kp, 10.0)
        for dds_index in self.config.unused_dds_indices:
            motor = low_cmd.motor_cmd[dds_index]
            self.assertEqual(motor.mode, 0)
            self.assertEqual(motor.kp, 0.0)
            self.assertEqual(motor.kd, 0.0)

    def test_policy_target_is_clipped_to_joint_limits(self):
        low_cmd = FakeLowCommand()
        target_buffer = R1TargetBuffer(self.config)
        target = target_buffer.update(self.config.position_upper + 10.0, generated_at=0.0)
        clipped_q = self.encoder.encode_policy(low_cmd, target, mode_machine=1)
        np.testing.assert_allclose(clipped_q, self.config.position_upper)

    def test_policy_velocity_and_effort_are_clipped(self):
        low_cmd = FakeLowCommand()
        target_buffer = R1TargetBuffer(self.config)
        target = target_buffer.update(
            self.config.default_q,
            dq=self.config.velocity_limits + 5.0,
            tau=-(self.config.effort_limits + 5.0),
            generated_at=0.0,
        )
        self.encoder.encode_policy(low_cmd, target, mode_machine=1)
        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor = low_cmd.motor_cmd[dds_index]
            self.assertAlmostEqual(motor.dq, self.config.velocity_limits[policy_index])
            self.assertAlmostEqual(motor.tau, -self.config.effort_limits[policy_index])

    def test_passive_uses_zero_kp_and_configured_damping(self):
        low_cmd = FakeLowCommand()
        measured_q = self.config.default_q + 0.01
        self.encoder.encode_passive(low_cmd, measured_q, mode_machine=2)
        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor = low_cmd.motor_cmd[dds_index]
            self.assertEqual(motor.mode, 1)
            self.assertEqual(motor.kp, 0.0)
            self.assertAlmostEqual(motor.kd, self.config.passive_kd[policy_index])
            self.assertAlmostEqual(motor.q, measured_q[policy_index])

    def test_crc_is_finalized_after_encoding(self):
        low_cmd = FakeLowCommand()
        crc = self.encoder.finalize_crc(low_cmd, lambda message: 0x12345678)
        self.assertEqual(crc, 0x12345678)
        self.assertEqual(low_cmd.crc, 0x12345678)

    def test_stale_target_is_rejected(self):
        target_buffer = R1TargetBuffer(self.config, clock=lambda: 0.0)
        target_buffer.update(self.config.default_q, generated_at=0.0)
        with self.assertRaises(StaleTargetError):
            target_buffer.snapshot(now=0.2, max_age_s=0.1)


if __name__ == "__main__":
    unittest.main()
