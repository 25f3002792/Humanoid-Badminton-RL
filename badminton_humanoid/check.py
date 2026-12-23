"""Check the Gymnasium API and measure headless simulation speed on YOUR machine."""
import argparse
import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from .env import BadmintonHumanoidEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    if a.steps < 1:
        p.error("steps must be positive")
    env = BadmintonHumanoidEnv(task="return")
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    action = np.zeros(env.model.nu, dtype=np.float32)
    start = time.perf_counter()
    for _ in range(a.steps):
        _, _, term, trunc, _ = env.step(action)
        if term or trunc:
            env.reset()
    elapsed = time.perf_counter()-start
    print(f"API passed; actions={env.action_space.shape}, observations={env.observation_space.shape}")
    print(f"{a.steps/elapsed:.1f} control steps/s (single env, headless, no policy updates)")
    print("Training speed differs; benchmark PPO before estimating a long run.")
    env.close()


if __name__ == "__main__":
    main()
