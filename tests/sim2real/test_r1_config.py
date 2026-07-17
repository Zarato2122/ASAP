import unittest

import numpy as np
import yaml

from sim2real.r1.config import R1DeploymentConfig
from tests.sim2real.common import REPO_ROOT, R1_CONFIG_PATH, load_config


class R1ConfigTest(unittest.TestCase):
    def test_joint_mapping_contract(self):
        config = load_config()
        self.assertEqual(config.num_joints, 26)
        self.assertEqual(config.policy_to_dds[14:16], (29, 30))
        self.assertEqual(config.policy_to_dds[16:21], (15, 16, 17, 18, 19))
        self.assertEqual(config.policy_to_dds[21:26], (22, 23, 24, 25, 26))
        self.assertEqual(
            config.unused_dds_indices,
            (14, 20, 21, 27, 28, 31, 32, 33, 34),
        )

    def test_deployment_config_matches_training_robot_contract(self):
        config = load_config()
        training_path = REPO_ROOT / "humanoidverse" / "config" / "robot" / "r1" / "r1.yaml"
        with training_path.open("r", encoding="utf-8") as file:
            training = yaml.safe_load(file)["robot"]

        self.assertEqual(tuple(training["dof_names"]), config.joint_names)
        expected_default = np.asarray(
            [training["init_state"]["default_joint_angles"][name] for name in config.joint_names]
        )
        np.testing.assert_allclose(config.default_q, expected_default)
        np.testing.assert_allclose(
            config.position_lower, training["dof_pos_lower_limit_list"]
        )
        np.testing.assert_allclose(
            config.position_upper, training["dof_pos_upper_limit_list"]
        )
        np.testing.assert_allclose(config.velocity_limits, training["dof_vel_limit_list"])
        np.testing.assert_allclose(config.effort_limits, training["dof_effort_limit_list"])

        expected_kp = []
        expected_kd = []
        for joint_name in config.joint_names:
            matching_groups = [
                group for group in training["control"]["stiffness"] if group in joint_name
            ]
            self.assertEqual(len(matching_groups), 1, joint_name)
            group = matching_groups[0]
            expected_kp.append(training["control"]["stiffness"][group])
            expected_kd.append(training["control"]["damping"][group])
        np.testing.assert_allclose(config.joint_kp, expected_kp)
        np.testing.assert_allclose(config.joint_kd, expected_kd)
        self.assertEqual(config.action_scale, training["control"]["action_scale"])

    def test_invalid_head_mapping_is_rejected(self):
        with R1_CONFIG_PATH.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        data["POLICY_TO_DDS"][14:16] = [31, 32]
        with self.assertRaisesRegex(ValueError, "head pitch/yaw"):
            R1DeploymentConfig.from_mapping(data)


if __name__ == "__main__":
    unittest.main()
