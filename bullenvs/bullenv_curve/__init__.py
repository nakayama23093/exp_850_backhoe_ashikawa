"""
Resistor for BullEnv
created      : 2024/07/26 by Nakayama Tatsuya 
forked from  : nfs/nakayama/inherit/bullenv_2024/bullenv_2024_master_0926/

final update : 2024/09/22 by *
"""

import gymnasium as gym
## automativally run when import BullEnv
gym.register(
    id='bullenv',
    entry_point='bullenv.bullenv_config:Config',
)
#train用シミュレーターなし環境
gym.register(
    id='bullenv_',
    entry_point='bullenv.bullenv_config_:Config',
)
