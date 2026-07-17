import unittest

import numpy as np

from sim2real.r1.state import R1StateDecoder, R1StateValidationError
from tests.sim2real.common import fake_low_state, load_config


class R1StateDecoderTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_decodes_non_contiguous_motors_in_policy_order(self):
        message = fake_low_state(self.config, crc=123, mode_machine=9)
        decoder = R1StateDecoder(
            self.config, crc_calculator=lambda state: 123, clock=lambda: 4.0
        )
        snapshot = decoder.decode(message)
        expected_q = np.asarray(self.config.policy_to_dds, dtype=np.float64) + 0.1
        expected_dq = -np.asarray(self.config.policy_to_dds, dtype=np.float64) - 0.2
        np.testing.assert_allclose(snapshot.dof_pos, expected_q)
        np.testing.assert_allclose(snapshot.dof_vel, expected_dq)
        self.assertAlmostEqual(snapshot.dof_pos[14], 29.1)
        self.assertAlmostEqual(snapshot.dof_pos[15], 30.1)
        self.assertEqual(snapshot.mode_machine, 9)
        self.assertEqual(snapshot.received_at, 4.0)

    def test_crc_mismatch_is_rejected(self):
        message = fake_low_state(self.config, crc=123)
        decoder = R1StateDecoder(self.config, crc_calculator=lambda state: 456)
        with self.assertRaisesRegex(R1StateValidationError, "CRC mismatch"):
            decoder.decode(message)

    def test_motor_error_is_recorded_by_dds_index(self):
        message = fake_low_state(self.config)
        message.motor_state[29].motorstate = 17
        decoder = R1StateDecoder(self.config, crc_calculator=lambda state: 123)
        snapshot = decoder.decode(message)
        self.assertEqual(snapshot.motor_errors, {29: 17})

    def test_non_finite_joint_state_is_rejected(self):
        message = fake_low_state(self.config)
        message.motor_state[30].q = np.nan
        decoder = R1StateDecoder(self.config, crc_calculator=lambda state: 123)
        with self.assertRaisesRegex(R1StateValidationError, "non-finite joint"):
            decoder.decode(message)


if __name__ == "__main__":
    unittest.main()
