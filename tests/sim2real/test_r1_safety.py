import unittest
from dataclasses import replace

import numpy as np

from sim2real.r1.safety import R1ControlState, R1SafetyController
from tests.sim2real.common import load_config, make_snapshot


class R1SafetyTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.safety = R1SafetyController(self.config, clock=lambda: 0.0)

    def test_required_state_sequence(self):
        self.assertEqual(self.safety.state, R1ControlState.DISCONNECTED)
        self.safety.on_valid_state(0.0)
        self.assertEqual(self.safety.state, R1ControlState.PASSIVE)
        self.safety.on_target(0.0)
        self.safety.request_fix_stand(now=0.0)
        self.assertEqual(self.safety.state, R1ControlState.FIX_STAND)
        self.safety.mark_fix_stand_complete()
        self.safety.request_policy(now=0.0)
        self.assertEqual(self.safety.state, R1ControlState.POLICY)
        self.safety.request_passive()
        self.assertEqual(self.safety.state, R1ControlState.PASSIVE)

    def test_policy_cannot_start_before_fix_stand_completes(self):
        self.safety.on_valid_state(0.0)
        self.safety.on_target(0.0)
        self.safety.request_fix_stand(now=0.0)
        with self.assertRaisesRegex(RuntimeError, "FixStand must complete"):
            self.safety.request_policy(now=0.0)

    def test_low_state_timeout_faults_active_control(self):
        snapshot = make_snapshot(self.config, timestamp=0.0)
        self.safety.on_valid_state(0.0)
        self.safety.on_target(0.0)
        self.safety.request_fix_stand(now=0.0)
        state = self.safety.evaluate(snapshot, now=self.config.state_timeout_s + 0.01)
        self.assertEqual(state, R1ControlState.FAULT)
        self.assertEqual(self.safety.fault_reason, "LowState timeout")

    def test_stale_target_faults_active_control(self):
        snapshot = make_snapshot(self.config, timestamp=0.15)
        self.safety.on_valid_state(0.15)
        self.safety.on_target(0.0)
        self.safety.state = R1ControlState.POLICY
        state = self.safety.evaluate(snapshot, now=0.15)
        self.assertEqual(state, R1ControlState.FAULT)
        self.assertEqual(self.safety.fault_reason, "policy target timeout")

    def test_bad_orientation_faults_fix_stand(self):
        half_sqrt = np.sqrt(0.5)
        snapshot = make_snapshot(
            self.config,
            timestamp=0.0,
            quaternion=[half_sqrt, half_sqrt, 0.0, 0.0],
        )
        self.safety.on_valid_state(0.0)
        self.safety.on_target(0.0)
        self.safety.request_fix_stand(now=0.0)
        state = self.safety.evaluate(snapshot, now=0.0)
        self.assertEqual(state, R1ControlState.FAULT)
        self.assertIn("orientation", self.safety.fault_reason)

    def test_motor_error_faults(self):
        snapshot = make_snapshot(self.config, timestamp=0.0, motor_errors={3: 5})
        self.safety.on_valid_state(0.0)
        state = self.safety.evaluate(snapshot, now=0.0)
        self.assertEqual(state, R1ControlState.FAULT)
        self.assertIn("motor errors", self.safety.fault_reason)

    def test_fault_requires_explicit_clear(self):
        self.safety.on_valid_state(0.0)
        self.safety.fault("original fault")
        self.safety.request_passive()
        self.safety.fault("replacement fault")
        self.assertEqual(self.safety.state, R1ControlState.FAULT)
        self.assertEqual(self.safety.fault_reason, "original fault")
        self.safety.on_valid_state(0.0)
        self.safety.clear_fault(now=0.0)
        self.assertEqual(self.safety.state, R1ControlState.PASSIVE)
        self.assertIsNone(self.safety.fault_reason)

    def test_joint_position_and_velocity_limits_fault(self):
        position_snapshot = make_snapshot(self.config, timestamp=0.0)
        position_snapshot.dof_pos[0] = (
            self.config.position_upper[0]
            + self.config.position_limit_margin_rad
            + 0.01
        )
        self.safety.on_valid_state(0.0)
        self.assertEqual(
            self.safety.evaluate(position_snapshot, now=0.0), R1ControlState.FAULT
        )
        self.assertIn("position", self.safety.fault_reason)

        safety = R1SafetyController(self.config, clock=lambda: 0.0)
        velocity_snapshot = make_snapshot(self.config, timestamp=0.0)
        velocity_snapshot.dof_vel[0] = self.config.velocity_limits[0] + 0.01
        safety.on_valid_state(0.0)
        self.assertEqual(
            safety.evaluate(velocity_snapshot, now=0.0), R1ControlState.FAULT
        )
        self.assertIn("velocity", safety.fault_reason)

    def test_mode_machine_change_faults_active_control(self):
        snapshot = make_snapshot(self.config, timestamp=0.0)
        self.safety.on_valid_state(0.0)
        self.safety.on_target(0.0)
        self.safety.request_fix_stand(now=0.0)
        self.assertEqual(
            self.safety.evaluate(snapshot, now=0.0), R1ControlState.FIX_STAND
        )
        changed = replace(
            make_snapshot(self.config, timestamp=0.01), mode_machine=2
        )
        self.safety.on_valid_state(0.01)
        self.safety.on_target(0.01)
        self.assertEqual(
            self.safety.evaluate(changed, now=0.01), R1ControlState.FAULT
        )
        self.assertIn("mode_machine changed", self.safety.fault_reason)


if __name__ == "__main__":
    unittest.main()
