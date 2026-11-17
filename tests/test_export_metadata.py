"""Metadata follows action order, even with passive joints and other entities."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mjlab  # noqa: F401
import numpy as np
import onnx
import torch
from mjlab.actuator.pd_actuator import IdealPdActuator
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.rl.exporter_utils import get_base_metadata as upstream_metadata

from booster_mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata


class ExportMetadataTests(unittest.TestCase):
    def make_env(
        self, names=("right", "left"), scale=None, passive=True, ctrl_ids=(3, 1, 4)
    ):
        joint_names = (
            ["head", "passive", "left", "right"]
            if passive
            else ["head", "left", "right"]
        )
        action = object.__new__(JointPositionAction)
        action.cfg = JointPositionActionCfg(entity_name="robot", actuator_names=(".*",))
        action._target_names = list(names)
        action._target_ids = torch.tensor([joint_names.index(n) for n in names])
        action._scale = torch.tensor([[0.12345678, 0.5]]) if scale is None else scale
        actuator = SimpleNamespace(
            target_names=["head", "left", "right"],
            global_ctrl_ids=torch.tensor(ctrl_ids),
        )
        robot = SimpleNamespace(
            joint_names=joint_names,
            actuators=[actuator],
            spec=SimpleNamespace(
                actuators=[
                    SimpleNamespace(target=name, id=i)
                    for i, name in enumerate(actuator.target_names)
                ]
            ),
            data=SimpleNamespace(
                default_joint_pos=torch.arange(len(joint_names)).float().unsqueeze(0)
            ),
        )
        gain, bias = np.zeros((5, 10)), np.zeros((5, 10))
        gain[:, 0] = [999, 20, 999, 10, 30]
        bias[:, 2] = -gain[:, 0] / 10
        return SimpleNamespace(
            scene={"robot": robot},
            action_manager=SimpleNamespace(get_term=lambda name: action),
            sim=SimpleNamespace(
                mj_model=SimpleNamespace(actuator_gainprm=gain, actuator_biasprm=bias)
            ),
            command_manager=SimpleNamespace(active_terms=["command"]),
            observation_manager=SimpleNamespace(
                active_terms={"actor": ["joint_pos"]},
                get_term_cfg=lambda group, name: SimpleNamespace(
                    scale=None,
                    clip=None,
                    flatten_history_dim=True,
                    history_length=1,
                ),
            ),
        )

    def test_subset_order_passive_joints_and_global_actuator_indices(self):
        metadata = get_base_metadata(self.make_env(), "test-run")
        self.assertEqual(metadata["joint_names"], ["right", "left"])
        self.assertEqual(metadata["default_joint_pos"], [3.0, 2.0])
        self.assertEqual(metadata["joint_stiffness"], [30.0, 20.0])
        self.assertEqual(metadata["joint_damping"], [3.0, 2.0])
        self.assertAlmostEqual(metadata["action_scale"][0], 0.12345678)
        self.assertEqual(metadata["action_scale"][1], 0.5)
        self.assertEqual(metadata["run_path"], "test-run")
        self.assertEqual(metadata["observation_names"], ["joint_pos"])

    def test_scalar_scale_expands_to_selected_joints(self):
        metadata = get_base_metadata(self.make_env(scale=0.25), "local")
        self.assertEqual(metadata["action_scale"], [0.25, 0.25])

    def test_full_joint_export_matches_existing_metadata(self):
        env = self.make_env(
            names=("head", "left", "right"),
            scale=torch.tensor([[0.1, 0.2, 0.3]]),
            passive=False,
            ctrl_ids=(0, 1, 2),
        )
        self.assertEqual(
            get_base_metadata(env, "local"), upstream_metadata(env, "local")
        )

    def test_python_pd_gains_follow_selected_action_order(self):
        env = self.make_env()
        actuator = object.__new__(IdealPdActuator)
        actuator._target_names = ["head", "left", "right"]
        actuator.stiffness = torch.tensor([[11.0, 22.0, 33.0]])
        actuator.damping = torch.tensor([[1.1, 2.2, 3.3]])
        env.scene["robot"].actuators = [actuator]
        metadata = get_base_metadata(env, "local")
        self.assertEqual(metadata["joint_stiffness"], [33.0, 22.0])
        self.assertAlmostEqual(metadata["joint_damping"][0], 3.3, places=5)
        self.assertAlmostEqual(metadata["joint_damping"][1], 2.2, places=5)

    def test_unactuated_target_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No actuator gains.*passive"):
            get_base_metadata(self.make_env(names=("right", "passive")), "local")

    def test_onnx_serialization_preserves_precision_and_replaces_existing_keys(self):
        metadata = get_base_metadata(self.make_env(), "test-run")
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["obs"], ["actions"])],
            "test",
            [onnx.helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, 2])],
            [
                onnx.helper.make_tensor_value_info(
                    "actions", onnx.TensorProto.FLOAT, [1, 2]
                )
            ],
        )
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "policy.onnx")
            onnx.save(onnx.helper.make_model(graph), path)
            attach_metadata_to_onnx(path, {"joint_names": ["stale"]})
            attach_metadata_to_onnx(path, metadata)
            model = onnx.load(path)
        properties = {entry.key: entry.value for entry in model.metadata_props}
        self.assertEqual(len(properties), len(model.metadata_props))
        self.assertEqual(properties["joint_names"], "right,left")
        self.assertEqual(properties["action_scale"], "0.12345678,0.50000000")


if __name__ == "__main__":
    unittest.main()
