"""加载 RMUC2027 分块高度场和独立的隧道顶板。"""

from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np


FIELD_DIR = Path(__file__).resolve().parents[2] / "assets/terrain/rmuc2027"
B_RED_CLEARANCE = 0.25
COLLISION_GROUP = 4
# 红方 B 洞中心为 (-12.1063, 0.9982)，入口前方的地面为 Z=0。
B_RED_SPAWN_XY = (-12.9063, 0.9982)


def load_field(tunnel_height=B_RED_CLEARANCE):
    if not np.isfinite(tunnel_height) or tunnel_height < B_RED_CLEARANCE:
        raise ValueError("红方 B 洞净高须为不小于 0.25 m 的有限数值")
    with ZipFile(FIELD_DIR / "heightfield_tiles.zip") as tiles:
        assets = {name: tiles.read(name) for name in tiles.namelist()}
    field = mujoco.MjSpec.from_file(str(FIELD_DIR / "scene_rmuc_tiled.xml"), assets=assets)

    # 半场坐标系有 1.5° 的滚转，沿世界 Z 轴同步移动顶板的外观和碰撞体。
    lift = tunnel_height - B_RED_CLEARANCE
    if lift:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, field.body("rmuc_level_north").quat)
        offset = lift * rotation.reshape(3, 3)[2]
        for name in ("rmuc_tunnel_roof_b_red", "rmuc_tunnel_roof_b_red_visual"):
            field.geom(name).pos[:] += offset

    for geom in field.geoms:
        if geom.contype:
            # 步兵碰撞体的 conaffinity 为 1，场地需要启用对应的碰撞位。
            geom.contype = 1
            if geom.rgba[3] == 0:
                # mj_ray 忽略透明几何体，使用查看器默认隐藏的组来保留测距。
                geom.group = COLLISION_GROUP
                geom.rgba[3] = 1.0
    return field


if __name__ == "__main__":
    from mujoco import viewer

    viewer.launch(load_field().compile())
