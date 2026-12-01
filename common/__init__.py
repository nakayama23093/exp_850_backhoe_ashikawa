"""
Resistor for Experiment Env
"""

import gymnasium as gym
## automativally run when import BullEnv


gym.register(
    id='experiment',
    entry_point='common.bullenv_wrapper:BullEnvWrapper',
)
