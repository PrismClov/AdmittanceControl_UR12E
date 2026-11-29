import unittest

import numpy as np

from identify_payload_multiround import build_pose_set, summarize_results
from payload_identification import GripperPayload


class PayloadMultiroundTest(unittest.TestCase):
    def test_builds_five_poses_at_fixed_tcp_position(self):
        original = [400.0, 100.0, 300.0, 10.0, 20.0, 30.0]
        poses = build_pose_set(original, 20.0)

        self.assertEqual(len(poses), 5)
        for _, pose in poses:
            np.testing.assert_allclose(pose[:3], original[:3])

    def test_summarizes_round_statistics(self):
        results = [
            GripperPayload(
                mass_kg=0.8,
                center_of_mass_m=np.array([0.01, 0.02, 0.03]),
                bias_wrench=np.zeros(6),
                force_rms_n=0.02,
                torque_rms_nm=0.001,
            ),
            GripperPayload(
                mass_kg=0.82,
                center_of_mass_m=np.array([0.03, 0.02, 0.05]),
                bias_wrench=np.ones(6),
                force_rms_n=0.04,
                torque_rms_nm=0.003,
            ),
        ]

        summary = summarize_results(results)

        self.assertAlmostEqual(summary["mass_kg_mean"], 0.81)
        self.assertAlmostEqual(
            summary["center_of_mass_m_mean"][0],
            0.02,
        )
        self.assertAlmostEqual(summary["force_rms_n_mean"], 0.03)


if __name__ == "__main__":
    unittest.main()
