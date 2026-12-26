"""20 cm 单级跳台，独立于普通上台阶课程。"""

from .stairs_up import PARAMETERS as STAIRS_UP, StairsUp

PRESET = "jump_step_20"
PARAMETER_KEY = PRESET
PARAMETERS = {**STAIRS_UP, "step_height": 0.20}
LEVELS = {0: {}}
TERRAIN_CLASS = StairsUp
