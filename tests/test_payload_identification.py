import unittest

import numpy as np
from scipy.spatial.transform import Rotation as R

from payload_identification import identify_gripper_payload


class FakeDashboard:
    def __init__(self, mass, com, bias, gravity=(0.0, 0.0, -9.81)):
        self.mass = mass
        self.com = np.asarray(com, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        self.gravity = np.asarray(gravity, dtype=float)
        self.pose = None

    def GetPose(self, user=0, tool=0):
        values = ",".join(f"{value:.9f}" for value in self.pose)
        return f"0,{{{values}}},GetPose();"

    def GetForce(self, tool=0):
        rotation = R.from_euler("xyz", self.pose[3:], degrees=True)
        gravity_tool = rotation.inv().apply(self.gravity)
        wrench = np.r_[
            self.mass * gravity_tool + self.bias[:3],
            np.cross(self.com, self.mass * gravity_tool) + self.bias[3:],
        ]
        values = ",".join(f"{value:.9f}" for value in wrench)
        return f"0,{{{values}}},GetForce(0);"


class PayloadIdentificationTest(unittest.TestCase):
    def setUp(self):
        self.poses = [
            [400, 100, 300, 0, 0, 0],
            [400, 100, 300, 15, 10, 5],
            [400, 100, 300, -15, 20, -10],
            [400, 100, 300, 10, -20, 15],
            [400, 100, 300, -20, -10, -15],
        ]
        self.mass = 0.7912
        self.com = np.array([0.015, -0.022, 0.041])
        self.bias = np.array([0.8, -1.2, 0.4, 0.03, -0.05, 0.02])

    def run_identification(self, known_mass_kg=None):
        dashboard = FakeDashboard(self.mass, self.com, self.bias)

        def move(pose):
            dashboard.pose = np.asarray(pose, dtype=float)

        return identify_gripper_payload(
            dashboard,
            self.poses,
            move,
            samples=3,
            interval_s=0,
            known_mass_kg=known_mass_kg,
        )

    def test_recovers_mass_com_and_bias(self):
        result = self.run_identification()
        self.assertAlmostEqual(result.mass_kg, self.mass, places=9)
        np.testing.assert_allclose(result.center_of_mass_m, self.com, atol=1e-9)
        np.testing.assert_allclose(result.bias_wrench, self.bias, atol=1e-9)
        self.assertFalse(result.mass_is_constrained)

    def test_known_mass_constrains_force_fit(self):
        result = self.run_identification(known_mass_kg=self.mass)
        self.assertAlmostEqual(result.mass_kg, self.mass)
        np.testing.assert_allclose(result.center_of_mass_m, self.com, atol=1e-9)
        np.testing.assert_allclose(result.bias_wrench, self.bias, atol=1e-9)
        self.assertTrue(result.mass_is_constrained)


if __name__ == "__main__":
    unittest.main()
