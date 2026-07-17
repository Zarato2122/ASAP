from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim2real.r1.config import R1DeploymentConfig
from sim2real.r1.state import R1StateSnapshot


REPO_ROOT = Path(__file__).resolve().parents[2]
R1_CONFIG_PATH = REPO_ROOT / "sim2real" / "config" / "r1_26dof.yaml"


def load_config(**overrides):
    config = R1DeploymentConfig.load(R1_CONFIG_PATH)
    return config.with_runtime_overrides(**overrides)


def make_snapshot(config, timestamp=0.0, quaternion=None, motor_errors=None):
    return R1StateSnapshot(
        received_at=float(timestamp),
        quaternion_wxyz=np.asarray(
            [1.0, 0.0, 0.0, 0.0] if quaternion is None else quaternion,
            dtype=np.float64,
        ),
        base_ang_vel=np.zeros(3, dtype=np.float64),
        dof_pos=config.default_q.copy(),
        dof_vel=np.zeros(config.num_joints, dtype=np.float64),
        mode_machine=1,
        motor_errors={} if motor_errors is None else dict(motor_errors),
    )


class FakeMotorCommand:
    def __init__(self):
        self.mode = 99
        self.q = 99.0
        self.dq = 99.0
        self.tau = 99.0
        self.kp = 99.0
        self.kd = 99.0


class FakeLowCommand:
    def __init__(self, capacity=35):
        self.mode_pr = 255
        self.mode_machine = 255
        self.motor_cmd = [FakeMotorCommand() for _ in range(capacity)]
        self.crc = 0


def fake_low_state(config, *, crc=123, mode_machine=1):
    motor_state = []
    for index in range(config.dds_motor_capacity):
        motor_state.append(
            SimpleNamespace(
                q=float(index) + 0.1,
                dq=-float(index) - 0.2,
                motorstate=0,
            )
        )
    return SimpleNamespace(
        crc=crc,
        mode_machine=mode_machine,
        imu_state=SimpleNamespace(
            quaternion=[1.0, 0.0, 0.0, 0.0],
            gyroscope=[0.1, 0.2, 0.3],
        ),
        motor_state=motor_state,
    )
