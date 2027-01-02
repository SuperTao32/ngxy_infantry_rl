"""加载 RMUC2027 场地，中央高地可在精确台阶和原始高度场之间切换。"""

from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np


FIELD_DIR = Path(__file__).resolve().parents[2] / "assets/terrain/rmuc2027"
B_RED_CLEARANCE = 0.25
COLLISION_GROUP = 4
# 红方 B 洞中心为 (-12.1063, 0.9982)，入口前方的地面为 Z=0。
B_RED_SPAWN_XY = (-12.9063, 0.9982)


# 只移除完整分块。X 是世界坐标，Y 是两个半场各自的局部坐标，避开凸沿两端的升高段。
_TILE_Y = (-6.26, -3.68)
_COLLISION = dict(group=COLLISION_GROUP, rgba=(0.10, 0.38, 0.62, 1.0), friction=(1., 0.005, 0.0001))


def _highland_entrance(field, side, approach_x, edge_x, end_x, south, north):
    """正面从地面升到 20 cm，跨过宽 15 cm 的 35 cm 凸沿后落在 30 cm 平台。"""
    x_min, x_max = sorted((approach_x, end_x))
    for geom in list(field.geoms):
        if geom.type != mujoco.mjtGeom.mjGEOM_HFIELD:
            continue
        x, y, _ = geom.pos
        if x_min < x < x_max and _TILE_Y[0] < y < _TILE_Y[1]:
            field.delete(geom)

    # 半场绕 X 轴旋转了 ±1.5°。在各台面高度求相邻分块的世界 Y，保证接缝处没有空隙。
    def bounds(z):
        result = []
        for half, y in zip(("south", "north"), _TILE_Y):
            body = field.body(f"rmuc_level_{half}")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, body.quat)
            result.append(body.pos[1] + (y - rotation[7] * (z - body.pos[2])) / rotation[4])
        return result

    prefix = f"rmuc_highland_{side}_"

    def box(name, x0, x1, bottom, top, span=None):
        y0, y1 = span or bounds(top)
        field.worldbody.add_geom(
            name=prefix + name, type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=((x0 + x1) / 2, (y0 + y1) / 2, (bottom + top) / 2),
            size=(abs(x1 - x0) / 2, (y1 - y0) / 2, (top - bottom) / 2), **_COLLISION,
        )

    direction = np.sign(end_x - edge_x)
    ridge_x = edge_x + direction * 0.80
    landing_x = ridge_x + direction * 0.15
    box("floor", approach_x, ridge_x, -0.05, 0.)
    box("step", edge_x, ridge_x, 0., 0.20, (south[0], north[0]))
    box("ridge", ridge_x, landing_x, 0., 0.35)
    box("landing", landing_x, end_x, 0., 0.30)

    # 首级两端为斜切边。按外观网格的前沿端点和凸沿端点插值，用凸棱柱补齐，避免矩形伸出场地。
    for suffix, (start_y, tip_y), cut_y in zip(("south", "north"), (south, north), bounds(0.20)):
        cut_x = edge_x + (ridge_x - edge_x) * (cut_y - start_y) / (tip_y - start_y)
        outline = [(edge_x, start_y), (ridge_x, start_y), (ridge_x, cut_y), (cut_x, cut_y)]
        vertices = [(x, y, z) for z in (0., 0.20) for x, y in outline]
        name = prefix + suffix
        field.add_mesh(name=name, uservert=np.ravel(vertices))
        field.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **_COLLISION)


def load_field(tunnel_height=B_RED_CLEARANCE, *, highland_collision="box"):
    if not np.isfinite(tunnel_height) or tunnel_height < B_RED_CLEARANCE:
        raise ValueError("红方 B 洞净高须为不小于 0.25 m 的有限数值")
    if highland_collision not in ("box", "hfield"):
        raise ValueError("highland_collision 须为 box 或 hfield")
    with ZipFile(FIELD_DIR / "heightfield_tiles.zip") as tiles:
        assets = {name: tiles.read(name) for name in tiles.namelist()}
    field = mujoco.MjSpec.from_file(str(FIELD_DIR / "scene_rmuc_tiled.xml"), assets=assets)

    if highland_collision == "box":
        # 各侧依次给出助跑区边界、首级前沿、落地区边界和南北两条斜边的 Y 端点。
        _highland_entrance(field, "west", -16.88, -16.00, -13.68, (-5.51899, -7.36269), (-4.10441, -2.96189))
        _highland_entrance(field, "east", -5.36, -6.36, -8.56, (-5.81246, -6.95498), (-4.39788, -2.55418))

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
