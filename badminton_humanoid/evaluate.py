"""Evaluate held-out seeds with frozen observation normalization; report real task metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
from .env import BadmintonHumanoidEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Run directory with policy.zip, vecnormalize.pkl, config.json")
    p.add_argument("--task", choices=BadmintonHumanoidEnv.TASKS, default=None)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--baseline", choices=["zero", "random"], default="zero")
    p.add_argument("--randomize", action="store_true", default=None)
    p.add_argument("--feed-spread", type=float, default=None)
    p.add_argument("--render", action="store_true")
    p.add_argument("--json", type=Path, help="Optional metrics output path")
    a = p.parse_args()
    if a.episodes < 1:
        p.error("episodes must be positive")
    config = json.loads((a.model/"config.json").read_text()) if a.model else {}
    task = a.task or config.get("task", "balance")
    randomize = a.randomize if a.randomize is not None else config.get("randomize", False)
    spread = a.feed_spread if a.feed_spread is not None else config.get("feed_spread", .03)
    env = BadmintonHumanoidEnv(task=task, randomize=randomize, feed_spread=spread,
                              render_mode="human" if a.render else None)
    vec = None
    if a.model:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        torch.set_num_threads(1)
        # A separate env supplies matching spaces; evaluation steps the raw env below.
        vec = VecNormalize.load(str(a.model/"vecnormalize.pkl"), DummyVecEnv([lambda: BadmintonHumanoidEnv(task=task)]))
        vec.training, vec.norm_reward = False, False
        model = PPO.load(str(a.model/"policy.zip"), device="cpu")
    outcomes, durations, errors, rewards = {}, [], [], []
    hits = clears = successes = falls = 0
    try:
        for episode in range(a.episodes):
            obs, info = env.reset(seed=a.seed+episode)
            env.action_space.seed(a.seed+episode)
            done, episode_reward = False, 0.0
            while not done:
                if a.model:
                    action, _ = model.predict(vec.normalize_obs(obs), deterministic=True)
                else:
                    action = np.zeros(env.model.nu) if a.baseline == "zero" else env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                done = terminated or truncated
                if a.render:
                    import time
                    time.sleep(env.dt)
            hits += info["hit"]
            clears += info["net_cleared"]
            successes += info["is_success"]
            falls += info["outcome"] == "fall"
            durations.append(info["sim_seconds"])
            rewards.append(episode_reward)
            if info["outcome"] == "legal_return":
                errors.append(info["landing_error"])
            outcomes[info["outcome"]] = outcomes.get(info["outcome"], 0)+1
    finally:
        env.close()
        if vec:
            vec.close()
    metrics = dict(task=task, episodes=a.episodes, seed_start=a.seed, seed_end=a.seed+a.episodes-1,
                   policy=str(a.model) if a.model else a.baseline, randomize=randomize, feed_spread=spread,
                   hit_rate=hits/a.episodes, net_clear_rate=clears/a.episodes,
                   success_rate=successes/a.episodes, fall_rate=falls/a.episodes,
                   mean_episode_seconds=float(np.mean(durations)),
                   mean_raw_reward=float(np.mean(rewards)),
                   mean_legal_landing_error_m=float(np.mean(errors)) if errors else None,
                   outcomes=outcomes)
    output = json.dumps(metrics, indent=2)
    print(output)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(output+"\n")


if __name__ == "__main__":
    main()
