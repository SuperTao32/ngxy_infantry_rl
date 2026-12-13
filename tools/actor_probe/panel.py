"""Genesis Viewer 面板，只通过请求队列修改仿真。"""

import csv
from io import StringIO
from math import radians, tan

from genesis.ext.pyrender.overlay.plugin import ImGuiOverlayPlugin

from .pose import RPY_FIELDS


POSE_CONTROLS = (
    (
        ("roll_deg", "Roll (deg)", 0.2, "%.2f"),
        ("pitch_deg", "Pitch (deg)", 0.2, "%.2f"),
        ("yaw_deg", "Yaw (deg)", 0.2, "%.2f"),
        ("height_m", "Base Z (m)", 0.001, "%.4f"),
    ),
    (
        ("left_leg_angle_deg", "Left angle (deg)", 0.2, "%.2f"),
        ("left_leg_length_m", "Left length (m)", 0.001, "%.4f"),
        ("right_leg_angle_deg", "Right angle (deg)", 0.2, "%.2f"),
        ("right_leg_length_m", "Right length (m)", 0.001, "%.4f"),
    ),
)

COMMAND_CONTROLS = (("Vx (m/s)", 0.01), ("Wz (rad/s)", 0.01), ("Height (m)", 0.001))


def _number(value):
    return "" if value is None else f"{value:+.7g}"


def _panel_width(view_width):
    return min(650.0, max(460.0, view_width * 0.50), view_width - 24.0)


def _draw_table(imgui, name, columns, rows):
    flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_v | imgui.TableFlags_.scroll_x | imgui.TableFlags_.scroll_y
    available = imgui.get_content_region_avail()
    style = imgui.get_style()
    # 为 _number 的符号、七位有效数字和指数留出固定宽度，实时更新时列宽保持稳定。
    value_width = imgui.calc_text_size("+8.888888e+888").x + 4.0
    index_width = max(32.0, imgui.calc_text_size("888").x)
    padding = 2.0 * style.cell_padding.x * (len(columns) - 1)
    value_columns = len(columns) - 2
    label_width = max(60.0, available.x - style.scrollbar_size - padding - index_width - value_columns * value_width)
    widths = (index_width, label_width) + (value_width,) * value_columns
    height = max(95.0, available.y)
    if imgui.begin_table(name, len(columns), flags, (0.0, height)):
        for header, width in zip(columns, widths, strict=True):
            imgui.table_setup_column(header, imgui.TableColumnFlags_.width_fixed, width)
        imgui.table_setup_scroll_freeze(1, 1)
        imgui.table_headers_row()
        for row in rows:
            for cell in row:
                if imgui.table_next_column():
                    cell_width = imgui.get_content_region_avail().x
                    imgui.text_unformatted(cell)
                    if imgui.is_item_hovered(imgui.HoveredFlags_.for_tooltip) and imgui.calc_text_size(cell).x > cell_width:
                        imgui.set_tooltip(cell)
        imgui.end_table()


class ProbeOverlay(ImGuiOverlayPlugin):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.pose_ref = None
        self.command_ref = None
        self.pose_draft = {}
        self.command_draft = []
        self.reset_options = (None, *session.reset_templates)
        self.reset_labels = ("Default pose", *session.reset_templates)
        self.reset_index = self.reset_options.index(session.reset_template)

    def _render_control_panel(self):
        imgui = self._imgui
        session = self.session
        snapshot = session.snapshot
        running = session.running
        if session.editor_pose is not self.pose_ref:
            self.pose_ref = session.editor_pose
            self.pose_draft = dict(self.pose_ref)
        if session.command is not self.command_ref:
            self.command_ref = session.command
            self.command_draft = list(self.command_ref)

        view = imgui.get_main_viewport()
        width = _panel_width(view.work_size.x)
        height = min(760.0, view.work_size.y - 24.0)
        position = (view.work_pos.x + max(0.0, view.work_size.x - width - 12.0), view.work_pos.y + 12.0)
        imgui.set_next_window_pos(position, imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((width, max(380.0, height)), imgui.Cond_.first_use_ever)
        visible, _ = imgui.begin("Actor Probe")
        if visible:
            if imgui.button("Pause" if running else "Run"):
                session.requests.put(("run", not running))
            imgui.same_line()
            imgui.begin_disabled(running)
            if imgui.button("Step"):
                session.requests.put(("step", None))
            imgui.end_disabled()
            imgui.same_line()
            if imgui.button("Copy frame CSV"):
                row = snapshot.csv_row()
                buffer = StringIO()
                writer = csv.DictWriter(buffer, fieldnames=tuple(row))
                writer.writeheader()
                writer.writerow(row)
                imgui.set_clipboard_text(buffer.getvalue())

            imgui.separator_text("Pose")
            if session.reset_templates:
                imgui.set_next_item_width(155.0)
                _, self.reset_index = imgui.combo("##reset_pose", self.reset_index, self.reset_labels)
                imgui.same_line()
            if imgui.button("Reset pose"):
                session.requests.put(("reset", self.reset_options[self.reset_index]))
            self._draw_pose(imgui, running)
            if session.error:
                imgui.text_wrapped(session.error)
            imgui.separator_text("Commands")
            self._draw_command(imgui)
            changed, enabled = imgui.checkbox("Motor torque output", session.torque_output_enabled)
            if changed:
                session.requests.put(("torque_output", enabled))

            mode = "Preview" if snapshot.preview else "Step"
            imgui.separator_text(f"{mode} {snapshot.step}  /  {snapshot.time_s:.3f} s")
            self._draw_actor(imgui, snapshot.frame)
        imgui.end()

    def _draw_pose(self, imgui, running):
        imgui.begin_disabled(running)
        changes = {}
        if imgui.begin_table("pose_controls", 2, imgui.TableFlags_.sizing_stretch_same):
            for controls in POSE_CONTROLS:
                imgui.table_next_column()
                for key, label, speed, display in controls:
                    imgui.set_next_item_width(85.0)
                    edited, value = imgui.drag_float(label, self.pose_draft[key], speed, format=display)
                    if edited:
                        self.pose_draft[key] = value
                        changes[key] = value
            imgui.end_table()
        if changes.keys() & RPY_FIELDS:
            # 用同一组欧拉角继续编辑，跨过俯仰 90° 时保留用户输入的角度表示。
            changes.update((key, self.pose_draft[key]) for key in RPY_FIELDS)
        if changes:
            self.session.requests.put(("pose", changes))
        imgui.end_disabled()

    def _draw_command(self, imgui):
        changed = False
        if imgui.begin_table("command_controls", len(COMMAND_CONTROLS), imgui.TableFlags_.sizing_stretch_same):
            for index, (label, speed) in enumerate(COMMAND_CONTROLS):
                imgui.table_next_column()
                imgui.set_next_item_width(75.0)
                edited, value = imgui.drag_float(label, self.command_draft[index], speed, format="%.3f")
                if edited:
                    self.command_draft[index] = value
                    changed = True
            imgui.end_table()
        if changed:
            self.session.requests.put(("command", tuple(self.command_draft)))

    def _draw_actor(self, imgui, frame):
        if imgui.begin_tab_bar("actor_io"):
            if imgui.begin_tab_item(f"Input ({len(frame.observations)})")[0]:
                _draw_table(
                    imgui, "obs", ("#", "Observation / unit", "Physical", "Input"),
                    (
                        (str(row.index), f"{row.name} [{row.unit}]" if row.unit else row.name,
                         _number(row.physical), _number(row.input))
                        for row in frame.observations
                    ),
                )
                imgui.end_tab_item()
            if imgui.begin_tab_item(f"Output ({len(frame.actions)})")[0]:
                _draw_table(
                    imgui, "actions", ("#", "Motor / target unit", "Raw", "Target", "Applied"),
                    (
                        (str(row.index), f"{row.name} [{row.unit}]", _number(row.raw), _number(row.target), _number(row.applied))
                        for row in frame.actions
                    ),
                )
                imgui.end_tab_item()
            imgui.end_tab_bar()


def attach_panel(viewer, session):
    robot_pos = session.env.robot.get_pos()[0].cpu().numpy()
    width, height = viewer.res
    with viewer.lock:
        # 把机器人移到面板左侧的视图区中心，保留当前观察方向。
        pose = viewer.camera_pose
        depth = (pose[:3, 3] - robot_pos) @ pose[:3, 2]
        shift = depth * tan(radians(viewer.camera_fov) / 2) * (_panel_width(width) + 12) / height
        pose[:3, 3] += shift * pose[:3, 0]
        viewer.set_camera_pose(pose=pose)
    return viewer.add_plugin(ProbeOverlay(session))
