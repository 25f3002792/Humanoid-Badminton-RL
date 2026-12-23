# Third-party components

`model.py` reads and adapts `gymnasium/envs/mujoco/assets/humanoid.xml` from the
user's installed Gymnasium package at runtime. The original XML is not bundled.
Gymnasium and its upstream OpenAI Gym model are MIT-licensed. Keep the installed
package's license notices when distributing an exported derivative model.

Source: https://github.com/Farama-Foundation/Gymnasium

MuJoCo, Gymnasium, NumPy, PyTorch and Stable-Baselines3 remain subject to their
respective licenses. This starter does not include their packages or weights.
