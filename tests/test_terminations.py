import unittest
from types import SimpleNamespace

import mjlab  # noqa: F401
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from booster_mjlab.mdp.terminations import excessive_velocity


class ExcessiveVelocityTests(unittest.TestCase):
    def test_strict_limits_and_full_3d_root_speed(self):
        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(
                        root_link_lin_vel_w=torch.tensor(
                            [
                                [6.0, 0.0, 8.0],
                                [6.0, 0.0, 8.1],
                                [0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0],
                            ]
                        ),
                        joint_vel=torch.tensor(
                            [[60.0, -60.0], [0.0, 0.0], [-60.1, 0.0], [0.0, 61.0]]
                        ),
                    )
                )
            }
        )
        self.assertEqual(excessive_velocity(env).tolist(), [False, True, True, True])
        selected = SceneEntityCfg("robot", joint_ids=[0])
        self.assertEqual(
            excessive_velocity(env, asset_cfg=selected).tolist(),
            [False, True, True, False],
        )
        self.assertEqual(
            excessive_velocity(
                env, max_root_linear_velocity=11.0, max_joint_velocity=62.0
            ).tolist(),
            [False, False, False, False],
        )


if __name__ == "__main__":
    unittest.main()
