"""python -m badminton_humanoid.train --task balance --steps 1000000"""
import argparse
import json
from pathlib import Path
import platform
import importlib.metadata
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from .env import BadmintonHumanoidEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=BadmintonHumanoidEnv.TASKS, default="balance")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=2)
    p.add_argument("--rollout", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/balance"))
    p.add_argument("--resume", type=Path, help="Directory containing policy.zip AND vecnormalize.pkl")
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--feed-spread", type=float, default=.03)
    p.add_argument("--subprocess", action="store_true", help="Benchmark first; processes can cost more for small batches")
    a = p.parse_args()
    if a.steps < 1 or a.envs < 1 or a.rollout*a.envs < 64:
        p.error("steps/envs must be positive, rollout*envs >= 64")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Output directory must be empty; choose a new --out to preserve prior runs")
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(task=a.task, randomize=a.randomize, feed_spread=a.feed_spread)
    raw = make_vec_env(BadmintonHumanoidEnv, n_envs=a.envs, seed=a.seed, env_kwargs=kwargs,
                       monitor_dir=str(a.out / "monitor"),
                       vec_env_cls=SubprocVecEnv if a.subprocess else DummyVecEnv)
    if a.resume:
        env = VecNormalize.load(str(a.resume/"vecnormalize.pkl"), raw)
        env.training, env.norm_reward = True, True
        model = PPO.load(str(a.resume/"policy.zip"), env=env, device=a.device)
        model.n_steps = a.rollout
        # Recreate rollout storage if continuing with a changed number of envs/steps.
        model.rollout_buffer = model.rollout_buffer_class(
            a.rollout, env.observation_space, env.action_space, device=model.device,
            gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=a.envs)
        model.set_random_seed(a.seed)
    else:
        env = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10)
        model = PPO("MlpPolicy", env, device=a.device, seed=a.seed, n_steps=a.rollout,
                    batch_size=64, n_epochs=5, learning_rate=3e-4, gamma=.99,
                    gae_lambda=.95, ent_coef=.005, target_kl=.03,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])), verbose=1)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config["python"] = platform.python_version()
    config["versions"] = {n: importlib.metadata.version(n) for n in ("gymnasium", "mujoco", "numpy", "torch", "stable-baselines3")}
    (a.out/"config.json").write_text(json.dumps(config, indent=2))
    try:
        model.learn(total_timesteps=a.steps, reset_num_timesteps=not bool(a.resume))
    finally:
        # Preserve a paired policy and observation-normalization snapshot, even on Ctrl+C.
        model.save(str(a.out/"policy.zip"))
        env.save(str(a.out/"vecnormalize.pkl"))
        env.close()
    print(f"Saved policy and normalization in {a.out}")


if __name__ == "__main__":
    main()
