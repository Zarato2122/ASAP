import unittest

from sim2real.r1.command import R1TargetBuffer
from sim2real.r1.safety import R1ControlState, R1SafetyController
from sim2real.r1.state import R1StateBuffer
from sim2real.r1.unitree_transport import UnitreeR1Transport
from tests.sim2real.common import FakeLowCommand, load_config, make_snapshot


class FakePublisher:
    def __init__(self):
        self.messages = []

    def Write(self, message):
        self.messages.append(message)


class FakeCrc:
    def Crc(self, message):
        del message
        return 0xAABBCCDD


class R1TransportTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.config = load_config()
        self.state_buffer = R1StateBuffer()
        self.target_buffer = R1TargetBuffer(self.config, clock=lambda: self.now)
        self.safety = R1SafetyController(self.config, clock=lambda: self.now)
        self.transport = UnitreeR1Transport(
            self.config,
            state_buffer=self.state_buffer,
            target_buffer=self.target_buffer,
            safety=self.safety,
            enable_commands=True,
            clock=lambda: self.now,
        )
        self.transport.low_cmd = FakeLowCommand()
        self.transport.publisher = FakePublisher()
        self.transport.crc = FakeCrc()

    def _set_state(self):
        snapshot = make_snapshot(self.config, timestamp=self.now)
        self.state_buffer.update(snapshot)
        self.safety.on_valid_state(snapshot.received_at)
        return snapshot

    def test_passive_writer_uses_current_position_and_crc(self):
        snapshot = self._set_state()
        self.transport._write_once()
        self.assertEqual(len(self.transport.publisher.messages), 1)
        self.assertEqual(self.transport.low_cmd.crc, 0xAABBCCDD)
        head_pitch = self.transport.low_cmd.motor_cmd[29]
        self.assertAlmostEqual(head_pitch.q, snapshot.dof_pos[14])
        self.assertEqual(head_pitch.kp, 0.0)

    def test_active_writer_uses_fresh_target(self):
        self._set_state()
        target = self.target_buffer.update(self.config.default_q, generated_at=self.now)
        self.safety.on_target(target.generated_at)
        self.safety.request_fix_stand(now=self.now)
        self.transport._write_once()
        self.assertEqual(self.safety.state, R1ControlState.FIX_STAND)
        self.assertEqual(len(self.transport.publisher.messages), 1)
        self.assertAlmostEqual(self.transport.low_cmd.motor_cmd[29].kp, 50.0)

    def test_stale_target_faults_and_writes_passive(self):
        self._set_state()
        target = self.target_buffer.update(self.config.default_q, generated_at=0.0)
        self.safety.on_target(target.generated_at)
        self.safety.state = R1ControlState.POLICY
        self.now = self.config.target_timeout_s + 0.01
        self._set_state()
        self.transport._write_once()
        self.assertEqual(self.safety.state, R1ControlState.FAULT)
        self.assertEqual(len(self.transport.publisher.messages), 1)
        self.assertEqual(self.transport.low_cmd.motor_cmd[29].kp, 0.0)

    def test_stale_low_state_stops_publishing(self):
        self._set_state()
        self.now = self.config.state_timeout_s + 0.01
        self.transport._write_once()
        self.assertEqual(self.safety.state, R1ControlState.FAULT)
        self.assertEqual(self.transport.publisher.messages, [])

    def test_writer_exception_faults_instead_of_escaping(self):
        self._set_state()
        self.transport.low_cmd = FakeLowCommand(capacity=2)
        with self.assertLogs("sim2real.r1.unitree_transport", level="ERROR"):
            self.transport._write_once()
        self.assertEqual(self.safety.state, R1ControlState.FAULT)
        self.assertIn("writer exception", self.safety.fault_reason)


if __name__ == "__main__":
    unittest.main()
