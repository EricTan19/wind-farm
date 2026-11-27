import unittest

import numpy as np

import counterfactual_wake as farm


class CounterfactualWakeTests(unittest.TestCase):
    def test_hold_replaces_only_one_target_and_preserves_actual_reward(self):
        heading = np.array([[5.0, -2.0, 0.0]])
        travel = np.zeros_like(heading)
        target = farm.project(heading, travel, np.array([[4.0, -4.0, 0.0]]), minute=0)
        np.testing.assert_allclose(target, [[6.8, -3.8, 0.0]])
        wind = np.broadcast_to([8.0, 270.0], (1, len(farm.RAMP_WEIGHTS), 2))

        def solver(points):
            # Give the three yaw coordinates distinct effects and include a load penalty.
            yaws = points[..., 2:]
            power = 3.0 - np.square(yaws) @ np.array([0.001, 0.002, 0.003])
            load = 0.2 + np.abs(yaws).sum(axis=-1) * 0.001
            return np.stack([power, load], axis=-1)

        original, energy, load = farm.reward_step(solver, heading, target, wind, False)[1:]
        differences, actual, actual_energy, actual_load = farm.reward_step(solver, heading, target, wind, True)
        np.testing.assert_allclose([actual, actual_energy, actual_load], [original, energy, load])
        for i in range(3):
            hold = target.copy()
            hold[:, i] = heading[:, i]
            hold_reward = farm.reward_step(solver, heading, hold, wind, False)[1]
            np.testing.assert_allclose(differences[:, i], original - hold_reward)
        self.assertEqual(differences[0, 2], 0)
        np.testing.assert_array_equal(heading, [[5, -2, 0]])
        np.testing.assert_allclose(target, [[6.8, -3.8, 0]])

    def test_heading_equal_to_wind_is_zero_floris_yaw(self):
        heading = np.full((1, 3), 8.0)
        wind = np.broadcast_to([7.0, 278.0], (1, len(farm.RAMP_WEIGHTS), 2))
        points = farm.ramp_points(heading, heading, wind)
        np.testing.assert_array_equal(points[..., 2:], np.zeros((1, len(farm.RAMP_WEIGHTS), 3)))

    def test_wind_reaches_each_record_at_the_matching_sample_time(self):
        samples = np.array([[8.0, 280.0], [7.0, 270.0], [6.0, 260.0]])
        np.testing.assert_array_equal(farm.profile(samples, [0.0, 600.0, 1200.0, 1800.0]),
                                      samples[[0, 1, 2, 2]])
        np.testing.assert_allclose(farm.profile(samples, [570.0, 1170.0]),
                                   [[7.5, 275.0], [6.5, 265.0]])
