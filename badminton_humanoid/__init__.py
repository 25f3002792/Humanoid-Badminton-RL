from gymnasium.envs.registration import register
from .env import BadmintonHumanoidEnv

register(id="BadmintonHumanoid-v0", entry_point="badminton_humanoid:BadmintonHumanoidEnv")
__all__ = ["BadmintonHumanoidEnv"]
