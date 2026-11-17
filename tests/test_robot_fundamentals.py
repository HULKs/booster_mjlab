"""CPU checks for robot configuration isolation and directional motor limits."""

import unittest
from dataclasses import asdict
from types import SimpleNamespace

import mjlab  # noqa: F401
import torch

from booster_mjlab.robots.booster_k1.actuators import ActuatorConfig
from booster_mjlab.robots.booster_k1.k1_constants import get_k1_robot_cfg
from booster_mjlab.robots.booster_k1.k1_parallel_constants import (
    get_k1_parallel_robot_cfg,
)
from booster_mjlab.robots.booster_k1.torque_speed import (
    BoosterPositionActuatorCfg,
    TorqueSpeedLimits,
)


class RobotConfigurationTests(unittest.TestCase):
    def test_mutations_do_not_escape_a_factory_result(self):
        for factory in (get_k1_robot_cfg, get_k1_parallel_robot_cfg):
            with self.subTest(factory=factory.__name__):
                first, second = factory(), factory()
                expected = asdict(second)
                first.init_state.joint_pos["Head_Yaw"] = 0.75
                first.init_state.joint_vel[".*"] = 1.0
                first.articulation.actuators[0].stiffness = 999.0
                first.articulation.soft_joint_pos_limit_factor = 0.5
                first.collisions[0].friction = (0.2, 0.3, 0.4)
                self.assertEqual(asdict(second), expected)
                self.assertEqual(asdict(factory()), expected)

    def test_caller_owned_initial_state_and_collisions_are_preserved(self):
        for factory in (get_k1_robot_cfg, get_k1_parallel_robot_cfg):
            with self.subTest(factory=factory.__name__):
                template = factory()
                expected = asdict(template)
                cfg = factory(template.init_state, template.collisions)
                cfg.init_state.joint_pos.clear()
                cfg.collisions[0].friction = (0.2, 0.3, 0.4)
                self.assertEqual(asdict(template), expected)


class TorqueSpeedTests(unittest.TestCase):
    @staticmethod
    def actuator(joint_ids, ctrl_ids, speed=20.0):
        motor = ActuatorConfig(
            armature=0.0,
            effort_limit=10.0,
            velocity_limit=speed,
            knee_point_velocity=10.0,
            stiffness=1.0,
            damping=1.0,
        )
        return SimpleNamespace(
            cfg=BoosterPositionActuatorCfg(
                target_names_expr=(".*",),
                motor=motor,
                effort_limit=10.0,
                stiffness=1.0,
                damping=1.0,
            ),
            target_ids=torch.tensor(joint_ids),
            global_ctrl_ids=torch.tensor(ctrl_ids),
        )

    def test_directional_bounds_and_global_control_mapping(self):
        limits = TorqueSpeedLimits([self.actuator([2, 0], [4, 1])])
        entity = SimpleNamespace(
            data=SimpleNamespace(
                joint_vel=torch.tensor(
                    [
                        [-15.0, 999.0, 15.0],
                        [0.0, 999.0, 25.0],
                        [-25.0, 999.0, -10.0],
                    ]
                )
            )
        )
        model = SimpleNamespace(actuator_forcerange=torch.full((3, 6, 2), 123.0))
        limits.update(entity, model)
        torch.testing.assert_close(
            model.actuator_forcerange[:, 4],
            torch.tensor(
                [
                    [-10.0, 5.0],
                    [-10.0, 0.0],
                    [-10.0, 10.0],
                ]
            ),
        )
        torch.testing.assert_close(
            model.actuator_forcerange[:, 1],
            torch.tensor(
                [
                    [-5.0, 10.0],
                    [-10.0, 10.0],
                    [0.0, 10.0],
                ]
            ),
        )
        self.assertTrue((model.actuator_forcerange[:, [0, 2, 3, 5]] == 123).all())

        previous = model.actuator_forcerange
        previous_values = previous.clone()
        model.actuator_forcerange = torch.zeros_like(previous)
        entity.data.joint_vel.zero_()
        limits.update(entity, model)
        torch.testing.assert_close(previous, previous_values)
        torch.testing.assert_close(
            model.actuator_forcerange[:, [4, 1]],
            torch.tensor([-10.0, 10.0]).expand(3, 2, 2),
        )

    def test_disabled_and_constant_cap_motors(self):
        for speed, expected in (
            (0.0, 0.0),
            (-1.0, 0.0),
            (None, 10.0),
            (float("inf"), 10.0),
        ):
            with self.subTest(speed=speed):
                limits = TorqueSpeedLimits([self.actuator([0], [0], speed)])
                entity = SimpleNamespace(
                    data=SimpleNamespace(
                        joint_vel=torch.tensor([[-100.0], [0.0], [100.0]])
                    )
                )
                model = SimpleNamespace(actuator_forcerange=torch.empty(3, 1, 2))
                limits.update(entity, model)
                torch.testing.assert_close(
                    model.actuator_forcerange,
                    torch.tensor([-expected, expected]).expand(3, 1, 2),
                )


if __name__ == "__main__":
    unittest.main()
