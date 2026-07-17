import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from sim2real.r1.observation import R1ObservationBuilder
from sim2real.r1.observation_fixture import (
    compare_observation_fixture,
    create_fixture_from_humanoidverse_rollout,
    load_observation_fixture,
    motion_length_from_reference,
)
from tests.sim2real.common import REPO_ROOT, load_config


class R1ObservationFixtureTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(motion_length_s=1.0)

    def _write_source_files(self, directory, frame_count=9):
        builder = R1ObservationBuilder(self.config)
        root_rot = []
        root_ang_vel = []
        dof = []
        dof_vel = []
        actions = []
        actor_obs = []
        motion_times = []

        for frame in range(frame_count):
            quaternion_wxyz = np.asarray([1.0, 0.0, 0.0, 0.0])
            ang_vel = np.asarray([0.01 * frame, -0.02 * frame, 0.03 * frame])
            q = self.config.default_q + np.linspace(-0.01, 0.01, 26) * frame
            dq = np.linspace(-0.1, 0.1, 26) * frame
            action = np.linspace(-0.2, 0.2, 26) * frame
            phase = (frame + 1) * self.config.policy_dt
            observation = builder.build(
                quaternion_wxyz=quaternion_wxyz,
                base_ang_vel=ang_vel,
                dof_pos=q,
                dof_vel=dq,
                previous_action=action,
                phase=phase,
            )[0]
            root_rot.append([0.0, 0.0, 0.0, 1.0])
            root_ang_vel.append(ang_vel)
            dof.append(q)
            dof_vel.append(dq)
            actions.append(action)
            actor_obs.append(observation)
            motion_times.append(phase - self.config.policy_dt)

        rollout = {
            "motion0": {
                "root_rot": np.asarray(root_rot),
                "root_ang_vel": np.asarray(root_ang_vel),
                "dof": np.asarray(dof),
                "dof_vel": np.asarray(dof_vel),
                "action": np.asarray(actions),
                "actor_obs": np.asarray(actor_obs),
                "motion_times": np.asarray(motion_times),
                "terminate": np.zeros(frame_count, dtype=np.bool_),
            }
        }
        rollout_path = directory / "rollout.pkl"
        joblib.dump(rollout, rollout_path)

        reference_path = directory / "reference.pkl"
        joblib.dump(
            {
                "motion": {
                    "dof": np.zeros((51, 26), dtype=np.float32),
                    "fps": 50,
                }
            },
            reference_path,
        )
        return rollout_path, reference_path

    def test_converts_and_replays_humanoidverse_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rollout_path, reference_path = self._write_source_files(directory)
            output_path = directory / "fixture.json"
            motion_length = motion_length_from_reference(
                reference_path, trusted_input=True
            )

            created = create_fixture_from_humanoidverse_rollout(
                rollout_path=rollout_path,
                output_path=output_path,
                config=self.config,
                motion_length_s=motion_length,
                trusted_input=True,
                observation_noise_disabled=True,
                compared_frames=5,
            )
            fixture = load_observation_fixture(output_path)
            replayed = compare_observation_fixture(fixture, self.config)

            self.assertTrue(created.passed)
            self.assertTrue(replayed.passed)
            self.assertEqual(replayed.compared_frames, 5)
            self.assertEqual(replayed.max_absolute_error, 0.0)

    def test_committed_isaac_gym_fixture_matches_deployment_builder(self):
        fixture = load_observation_fixture(
            REPO_ROOT / "tests" / "fixtures" / "r1_isaac_actor_observation_smoke.json"
        )

        result = compare_observation_fixture(fixture, self.config)

        self.assertTrue(result.passed)
        self.assertEqual(result.compared_frames, 4)
        self.assertLess(result.max_absolute_error, 4e-7)

    def test_reports_first_changed_observation_value(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rollout_path, _ = self._write_source_files(directory)
            output_path = directory / "fixture.json"
            create_fixture_from_humanoidverse_rollout(
                rollout_path=rollout_path,
                output_path=output_path,
                config=self.config,
                motion_length_s=1.0,
                trusted_input=True,
                observation_noise_disabled=True,
                compared_frames=5,
            )
            fixture = copy.deepcopy(load_observation_fixture(output_path))
            fixture["frames"][4]["expected_observation"][29] += 0.5

            result = compare_observation_fixture(fixture, self.config)

            self.assertFalse(result.passed)
            self.assertEqual(result.first_failure_frame, 4)
            self.assertEqual(result.first_failure_index, 29)
            self.assertGreater(
                result.per_field_max_absolute_error["dof_pos"], 0.49
            )

    def test_rejects_contract_from_different_policy_dt(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rollout_path, _ = self._write_source_files(directory)
            output_path = directory / "fixture.json"
            create_fixture_from_humanoidverse_rollout(
                rollout_path=rollout_path,
                output_path=output_path,
                config=self.config,
                motion_length_s=1.0,
                trusted_input=True,
                observation_noise_disabled=True,
                compared_frames=5,
            )
            different_config = replace(self.config, policy_dt=0.01)
            with self.assertRaisesRegex(ValueError, "different deployment contract"):
                compare_observation_fixture(
                    load_observation_fixture(output_path), different_config
                )

    def test_requires_explicit_trust_and_noise_acknowledgement(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rollout_path, reference_path = self._write_source_files(directory)
            with self.assertRaisesRegex(ValueError, "can execute code"):
                motion_length_from_reference(reference_path)
            with self.assertRaisesRegex(ValueError, "observation noise"):
                create_fixture_from_humanoidverse_rollout(
                    rollout_path=rollout_path,
                    output_path=directory / "fixture.json",
                    config=self.config,
                    motion_length_s=1.0,
                    trusted_input=True,
                )


if __name__ == "__main__":
    unittest.main()
