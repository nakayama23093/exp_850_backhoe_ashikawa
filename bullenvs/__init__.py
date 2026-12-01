"""
Resistor for BullEnv
created      : 2024/07/26 by Nakayama Tatsuya 
forked from  : nfs/nakayama/inherit/bullenv_2024/bullenv_2024_master_0926/

final update : 2024/09/22 by *
"""

import gymnasium as gym
## automativally run when import BullEnv

gym.register(
    id='bullenv-yamamoto',
    entry_point='bullenvs.bullenv_exp_yamamoto.bullenv_config:Config',
)

gym.register(
    id='hoeenv-taniguchi',
    entry_point='bullenvs.hoeenv_exp_taniguchi.bullenv_config:Config',
)

gym.register(
    id='hoeenv-taniguchi-2D',
    entry_point='bullenvs.hoeenv_exp_taniguchi_2D.bullenv_config:Config',
)

gym.register(
    id='bullenv-master',
    entry_point='bullenvs.master.bullenv_config:Config',
)
gym.register(
    id='testenv',
    entry_point='bullenvs.master.testenv:TestEnv',
)

gym.register(
    id='bullenv-sugai',
    entry_point='bullenvs.bullenv_exp_sugai.bullenv_config:Config',
)

gym.register(
    id = 'bullenv-curve',
    entry_point='bullenvs.bullenv_curve.bullenv_config:Config',
)

gym.register(
    id = 'bullenv-pile',
    entry_point='bullenvs.bullenv_pile_shape.bullenv_config:Config',
)