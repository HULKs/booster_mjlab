"""FastSAC checkpoint loading through the runner used by playback."""

import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mjlab  # noqa: F401  # Discover tasks before importing booster config.
import torch
from tensordict import TensorDict

from booster_mjlab.rl.config import RslRlFastSacRunnerCfg
from booster_mjlab.rl.fast_sac import FastSACRunner


class FastSACCheckpointTests(unittest.TestCase):
    def make_runner(self) -> FastSACRunner:
        cfg = RslRlFastSacRunnerCfg(upload_model=False)
        cfg.algorithm.compile = False
        cfg.algorithm.amp = False
        cfg.algorithm.actor_hidden_dim = 16
        cfg.algorithm.critic_hidden_dim = 16
        cfg.algorithm.num_atoms = 11
        cfg.algorithm.buffer_size = 4
        obs = TensorDict(
            {"actor": torch.zeros(2, 4), "critic": torch.zeros(2, 6)},
            batch_size=[2],
        )
        env = SimpleNamespace(
            num_envs=2,
            num_actions=2,
            cfg={},
            unwrapped=SimpleNamespace(common_step_counter=123),
            get_observations=lambda: obs,
        )
        return FastSACRunner(env, asdict(cfg), device="cpu")

    def make_trained_runner(self) -> FastSACRunner:
        runner = self.make_runner()
        # Fresh actors have zero output weights, which would hide normalization errors.
        with torch.no_grad():
            runner.alg.actor.fc_mu.weight.copy_(
                torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
            )
        runner.alg.obs_normalizer(torch.arange(16).reshape(4, 4).float())
        runner.alg.critic_obs_normalizer(torch.arange(24).reshape(4, 6).float())
        return runner

    def assert_state_equal(self, expected: dict, actual: dict) -> None:
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)

    def test_actor_only_playback_preserves_actions(self):
        trained = self.make_trained_runner()
        probe = TensorDict({"actor": torch.arange(8).reshape(2, 4).float()}, [2])
        expected_actions = trained.get_inference_policy()(probe)
        loaded = self.make_runner()
        critic_before = {
            key: value.clone() for key, value in loaded.alg.critic.state_dict().items()
        }
        critic_norm_before = {
            key: value.clone()
            for key, value in loaded.alg.critic_obs_normalizer.state_dict().items()
        }
        with TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "policy.pt")
            trained.save(checkpoint)
            loaded.load(checkpoint, load_cfg={"actor": True}, map_location="cpu")

        self.assert_state_equal(
            trained.alg.obs_normalizer.state_dict(),
            loaded.alg.obs_normalizer.state_dict(),
        )
        torch.testing.assert_close(
            expected_actions, loaded.get_inference_policy()(probe), rtol=0, atol=0
        )
        self.assert_state_equal(critic_before, loaded.alg.critic.state_dict())
        self.assert_state_equal(
            critic_norm_before, loaded.alg.critic_obs_normalizer.state_dict()
        )

    def test_full_resume_restores_both_normalizers(self):
        trained = self.make_trained_runner()
        loaded = self.make_runner()
        with TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "policy.pt")
            trained.save(checkpoint)
            loaded.load(checkpoint, map_location="cpu")

        self.assert_state_equal(
            trained.alg.obs_normalizer.state_dict(),
            loaded.alg.obs_normalizer.state_dict(),
        )
        self.assert_state_equal(
            trained.alg.critic_obs_normalizer.state_dict(),
            loaded.alg.critic_obs_normalizer.state_dict(),
        )

    def test_critic_only_load_leaves_actor_normalization_unchanged(self):
        trained = self.make_trained_runner()
        loaded = self.make_runner()
        actor_norm_before = {
            key: value.clone()
            for key, value in loaded.alg.obs_normalizer.state_dict().items()
        }
        with TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "policy.pt")
            trained.save(checkpoint)
            loaded.load(checkpoint, load_cfg={"critic": True}, map_location="cpu")

        self.assert_state_equal(
            actor_norm_before, loaded.alg.obs_normalizer.state_dict()
        )
        self.assert_state_equal(
            trained.alg.critic_obs_normalizer.state_dict(),
            loaded.alg.critic_obs_normalizer.state_dict(),
        )


if __name__ == "__main__":
    unittest.main()
