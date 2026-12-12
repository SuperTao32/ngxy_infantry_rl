"""为离线回放和串口验证加载当前辨识参数。"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.sysid.gas_spring import GAS_SPRING_FIT_NOMINALS
from tools.sysid.legs import sysid_leg
from tools.sysid.wheels import sysid_wheels


def load_params(cfg, path: Path | None):
    is_wheels = isinstance(cfg, sysid_wheels.SysIDConfig)
    if path is None:
        return sysid_wheels.build_params(cfg) if is_wheels else sysid_leg.build_params(cfg)

    with np.load(path, allow_pickle=False) as saved:
        if is_wheels:
            has_armature = any(f"armature_{side}" in saved for side in sysid_wheels.WHEEL_JOINTS)
            params = sysid_wheels.build_params(cfg, include_armature=has_armature)
        else:
            gas_spring = tuple(name for name in GAS_SPRING_FIT_NOMINALS if f"gas_spring_{name}" in saved)
            params = sysid_leg.build_params(replace(cfg, fit_gas_spring=gas_spring))
        for name, parameter in params.items():
            if name not in saved:
                raise ValueError(f"{path}: 缺少参数 {name}")
            value = np.asarray(saved[name], dtype=float)
            if value.size != 1 or not np.isfinite(value.item()) or value.item() < 0:
                raise ValueError(f"{path}: {name} 必须为有限非负标量")
            parameter.value = value.reshape(parameter.value.shape)
    return params
