import unittest

import numpy as np

from sim2real.r1.runtime import R1MotionTrackingRuntime
from sim2real.r1.safety import R1ControlState
from tests.sim2real.common import load_config, make_snapshot


class ConstantPolicy:
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)
        self.observations = []

    def __call__(self, observation):
        self.observations.append(observation.copy())
        return self.action[None, :]


class RaisingPolicy:
    def __call__(self, observation):
        del observation
        raise RuntimeError("inference failed")


class R1RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.config = load_config(motion_length_s=1.0)
        self.policy = ConstantPolicy(np.ones(26))
        self.runtime = R1MotionTrackingRuntime(
            self.config, self.policy, clock=lambda: self.now
        )

    def _update_state(self):
        self.runtime.handle_state(make_snapshot(self.config, timestamp=self.now))

    def _complete_fix_stand(self):
        self._update_state()
        self.runtime.begin_fix_stand(now=self.now)
        count = int(np.ceil(self.config.fix_stand_duration_s / self.config.policy_dt)) + 1
        for _ in range(count):
            self.now += self.config.policy_dt
            self._update_state()
            result = self.runtime.step(now=self.now)
            self.assertNotEqual(result.state, R1ControlState.FAULT)
        self.assertTrue(self.runtime.safety.fix_stand_complete)

    def test_fix_stand_then_policy_builds_425_values_and_rate_limits_target(self):
        self._complete_fix_stand()
        self.runtime.activate_policy(now=self.now)
        self.now += self.config.policy_dt
        self._update_state()
        result = self.runtime.step(now=self.now)
        self.assertEqual(result.state, R1ControlState.POLICY)
        self.assertEqual(result.observation.shape, (1, 425))
        np.testing.assert_allclose(result.raw_action, np.ones(26))
        np.testing.assert_allclose(
            result.target.q,
            np.clip(
                self.config.default_q + self.config.max_target_step_rad,
                self.config.position_lower,
                self.config.position_upper,
            ),
        )
        self.assertAlmostEqual(result.phase, self.config.policy_dt)
        np.testing.assert_allclose(result.observation[0, :26], np.zeros(26))

        self.now += self.config.policy_dt
        self._update_state()
        second = self.runtime.step(now=self.now)
        np.testing.assert_allclose(second.observation[0, :26], np.ones(26))

    def test_non_finite_policy_action_faults(self):
        self.policy.action[0] = np.nan
        self._complete_fix_stand()
        self.runtime.activate_policy(now=self.now)
        self.now += self.config.policy_dt
        self._update_state()
        result = self.runtime.step(now=self.now)
        self.assertEqual(result.state, R1ControlState.FAULT)
        self.assertIn("non-finite", self.runtime.safety.fault_reason)

    def test_wrong_policy_shape_faults(self):
        self.policy.action = np.zeros(25)
        self._complete_fix_stand()
        self.runtime.activate_policy(now=self.now)
        self.now += self.config.policy_dt
        self._update_state()
        result = self.runtime.step(now=self.now)
        self.assertEqual(result.state, R1ControlState.FAULT)
        self.assertIn("shape", self.runtime.safety.fault_reason)

    def test_policy_exception_faults_without_escaping(self):
        self.runtime.policy = RaisingPolicy()
        self._complete_fix_stand()
        self.runtime.activate_policy(now=self.now)
        self.now += self.config.policy_dt
        self._update_state()
        result = self.runtime.step(now=self.now)
        self.assertEqual(result.state, R1ControlState.FAULT)
        self.assertIn("inference failed", self.runtime.safety.fault_reason)


if __name__ == "__main__":
    unittest.main()
