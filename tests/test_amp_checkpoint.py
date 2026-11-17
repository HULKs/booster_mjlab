"""AMP construction and component loading without motion downloads or simulation."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import mjlab  # noqa: F401
import torch
from mjlab.rl import MjlabOnPolicyRunner
from tensordict import TensorDict

from booster_mjlab.amp.algorithms.amp_ppo import AmpPPO
from booster_mjlab.amp.runners.amp_on_policy_runner import (
    AmpOnPolicyRunner,
    AmpOnPolicyRunnerCfg,
)


class CustomAmpPPO(AmpPPO):
    pass


class AmpCheckpointTests(unittest.TestCase):
    def make_algorithm(self, cls=AmpPPO, discriminator_inputs=3):
        cfg = asdict(AmpOnPolicyRunnerCfg())
        cfg["actor"]["hidden_dims"] = [8]
        cfg["critic"]["hidden_dims"] = [8]
        cfg["num_steps_per_env"] = 2
        cfg["algorithm"]["class_name"] = f"{cls.__module__}:{cls.__qualname__}"
        obs = TensorDict(
            {
                "actor": torch.zeros(2, 4),
                "critic": torch.zeros(2, 6),
                "amp": torch.zeros(2, discriminator_inputs),
            },
            [2],
        )
        discriminator = torch.nn.Linear(discriminator_inputs, 1)
        amp = SimpleNamespace(
            discriminator=discriminator,
            optimizer=torch.optim.Adam(discriminator.parameters(), lr=0.002),
        )
        env = SimpleNamespace(
            num_actions=2, num_envs=2, cfg={}, get_observations=lambda: obs
        )
        with (
            patch(
                "booster_mjlab.amp.algorithms.amp_ppo.construct_amp",
                return_value=(amp, None),
            ),
            redirect_stdout(io.StringIO()),
        ):
            return MjlabOnPolicyRunner(env, cfg, device="cpu").alg

    def assert_model_equal(self, expected, actual):
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(value, actual.state_dict()[name], rtol=0, atol=0)

    def test_factory_constructs_requested_subclass(self):
        self.assertIsInstance(self.make_algorithm(CustomAmpPPO), CustomAmpPPO)

    def test_actor_only_ignores_incompatible_discriminator_and_preserves_critic(self):
        source = self.make_algorithm(discriminator_inputs=4)
        target = self.make_algorithm()
        critic_before = {k: v.clone() for k, v in target.critic.state_dict().items()}
        discriminator_before = {
            k: v.clone() for k, v in target.amp.discriminator.state_dict().items()
        }
        self.assertFalse(target.load(source.save(), {"actor": True}, strict=True))
        self.assert_model_equal(source.actor, target.actor)
        for name, value in critic_before.items():
            torch.testing.assert_close(value, target.critic.state_dict()[name])
        for name, value in discriminator_before.items():
            torch.testing.assert_close(
                value, target.amp.discriminator.state_dict()[name]
            )
        self.assertEqual(target.discriminator_optimizer.state, {})

    def test_actor_only_remains_strict(self):
        source = self.make_algorithm().save()
        source["actor_state_dict"].pop(next(iter(source["actor_state_dict"])))
        with self.assertRaises(RuntimeError):
            self.make_algorithm().load(source, {"actor": True}, strict=True)

    def test_full_resume_restores_models_and_optimizers(self):
        source, target = self.make_algorithm(), self.make_algorithm()
        for optimizer in (source.optimizer, source.discriminator_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = 0.003
                for parameter in group["params"]:
                    parameter.grad = torch.ones_like(parameter)
            optimizer.step()
        self.assertTrue(target.load(source.save(), None, strict=True))
        self.assert_model_equal(source.actor, target.actor)
        self.assert_model_equal(source.critic, target.critic)
        self.assert_model_equal(source.amp.discriminator, target.amp.discriminator)
        for optimizer in (target.optimizer, target.discriminator_optimizer):
            self.assertEqual(optimizer.param_groups[0]["lr"], 0.003)
            self.assertTrue(optimizer.state)
            for state in optimizer.state.values():
                self.assertEqual(state["step"].item(), 1)

    def test_discriminator_weights_and_optimizer_can_be_selected_independently(self):
        source, target = self.make_algorithm(), self.make_algorithm()
        source.discriminator_optimizer.param_groups[0]["lr"] = 0.004
        target.load(source.save(), {"discriminator": True}, strict=True)
        self.assert_model_equal(source.amp.discriminator, target.amp.discriminator)
        self.assertEqual(target.discriminator_optimizer.param_groups[0]["lr"], 0.002)
        target.load(source.save(), {"discriminator_optimizer": True}, strict=True)
        self.assertEqual(target.discriminator_optimizer.param_groups[0]["lr"], 0.004)

    def test_warm_start_selects_discriminator_without_optimizers(self):
        runner = object.__new__(AmpOnPolicyRunner)
        runner.cfg = {"warm_start": True}
        with (
            patch.object(MjlabOnPolicyRunner, "load", return_value={}) as load,
            redirect_stdout(io.StringIO()),
        ):
            runner.load("checkpoint.pt")
        self.assertEqual(
            load.call_args.kwargs["load_cfg"],
            {
                "actor": True,
                "critic": True,
                "discriminator": True,
            },
        )
        with patch.object(MjlabOnPolicyRunner, "load", return_value={}) as load:
            runner.load("checkpoint.pt", load_cfg={"actor": True})
        self.assertEqual(load.call_args.kwargs["load_cfg"], {"actor": True})


if __name__ == "__main__":
    unittest.main()
