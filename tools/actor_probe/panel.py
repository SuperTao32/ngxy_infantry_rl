"""Actor Probe 面板，只通过请求队列修改仿真。"""

import csv
from io import StringIO
from math import radians, tan

import numpy as np
from imgui_bundle import implot

from . import GENESIS_SIMULATION_SWITCHES, IMU_ANGLE_FIELDS, IMU_POSITION_FIELDS
from .inference import IMU_AXES, IMU_UNITS
from .pose_geometry import RPY_FIELDS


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
PLOT_SIGNALS = ("Target / Feedback", "Velocity", "Motor torque", "IMU")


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


def _imu_plots(samples):
    plots = []
    for group, unit in (*IMU_UNITS.items(), ("imu_lin_acc", "m/s²")):
        series = []
        for axis in IMU_AXES:
            channel = f"{group}.{axis}"
            series.append((axis, [sample.imu.get(channel) for sample in samples]))
        plots.append((group, unit, series))
    return plots


class ProbePanel:
    def __init__(self, session):
        self.session = session
        self.pose_ref = None
        self.command_ref = None
        self.leg_motor_bias_ref = None
        self.imu_mount_ref = None
        self.pose_draft = {}
        self.command_draft = []
        self.leg_motor_bias_draft = {}
        self.imu_mount_draft = {}
        self.reset_options = (None, *session.reset_templates)
        self.reset_labels = ("Default pose", *session.reset_templates)
        self.reset_index = self.reset_options.index(session.reset_template)
        env = session.env
        self.plot_groups = (
            ("Left leg", (env.leg_front_joint_indices[0], env.leg_rear_joint_indices[0])),
            ("Right leg", (env.leg_front_joint_indices[1], env.leg_rear_joint_indices[1])),
            ("Left wheel", (env.num_joints,)),
            ("Right wheel", (env.num_joints + 1,)),
        )
        self.plot_enabled = dict.fromkeys((label for label, _ in self.plot_groups), True)
        self.plot_signal_index = 0
        self._plot_ctx = None

    def close(self):
        if self._plot_ctx is not None:
            implot.destroy_context(self._plot_ctx)
            self._plot_ctx = None

    def draw(self, imgui, *, dock_right=False):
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
        flags = 0
        if dock_right:
            position = (view.work_pos.x + view.work_size.x - width, view.work_pos.y)
            size = (width, view.work_size.y)
            condition = imgui.Cond_.always
            flags = imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_collapse
        else:
            position = (view.work_pos.x + max(0.0, view.work_size.x - width - 12.0), view.work_pos.y + 12.0)
            size = (width, max(380.0, min(760.0, view.work_size.y - 24.0)))
            condition = imgui.Cond_.first_use_ever
        imgui.set_next_window_pos(position, condition)
        imgui.set_next_window_size(size, condition)
        visible, _ = imgui.begin("Actor Probe", flags=flags)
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

            imgui.separator_text("Commands")
            self._draw_command(imgui)
            imgui.separator_text("Simulation")
            for name in session.simulation_options:
                label = GENESIS_SIMULATION_SWITCHES[name]
                changed, enabled = imgui.checkbox(label, session.simulation_options[name])
                if changed:
                    session.requests.put(("simulation", (name, enabled)))
            changed, enabled = imgui.checkbox("Motor torque output", session.torque_output_enabled)
            if changed:
                session.requests.put(("torque_output", enabled))
            self._draw_leg_motor_bias(imgui)
            self._draw_imu_mount(imgui)
            if session.error:
                imgui.text_wrapped(session.error)

            mode = "Preview" if snapshot.preview else "Step"
            imgui.separator_text(f"{mode} {snapshot.step}  /  {snapshot.time_s:.3f} s")
            self._draw_actor(imgui, snapshot.frame, running)
        imgui.end()

    def _draw_pose(self, imgui, running):
        imgui.separator_text("Pose")
        if self.session.reset_templates:
            imgui.set_next_item_width(155.0)
            _, self.reset_index = imgui.combo("##reset_pose", self.reset_index, self.reset_labels)
            imgui.same_line()
        if imgui.button("Reset pose"):
            self.session.requests.put(("reset", self.reset_options[self.reset_index]))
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

    def _draw_leg_motor_bias(self, imgui):
        if not imgui.collapsing_header("Leg motor bias (rad)"):
            return
        bias = self.session.leg_motor_bias
        if bias is not self.leg_motor_bias_ref:
            self.leg_motor_bias_ref = bias
            self.leg_motor_bias_draft = bias.copy()
        changes = {}
        if imgui.begin_table("leg_motor_bias", 2, imgui.TableFlags_.sizing_stretch_same):
            for name, value in self.leg_motor_bias_draft.items():
                imgui.table_next_column()
                imgui.set_next_item_width(75.0)
                edited, value = imgui.drag_float(name, value, 0.001, format="%.4f")
                if edited:
                    self.leg_motor_bias_draft[name] = value
                    changes[name] = value
            imgui.end_table()
        if changes:
            self.session.requests.put(("leg_motor_bias", changes))

    def _draw_imu_mount(self, imgui):
        if not imgui.collapsing_header("IMU mount offsets"):
            return
        mount = self.session.imu_mount
        if mount is not self.imu_mount_ref:
            self.imu_mount_ref = mount
            self.imu_mount_draft = mount.copy()
        changes = {}
        for keys, label, speed, display in (
            (IMU_POSITION_FIELDS, "X / Y / Z (m)", 0.001, "%.4f"),
            (IMU_ANGLE_FIELDS, "Roll / Pitch / Yaw (deg)", 0.2, "%.2f"),
        ):
            imgui.set_next_item_width(225.0)
            edited, values = imgui.drag_float3(label, [self.imu_mount_draft[key] for key in keys], speed, format=display)
            if edited:
                changes.update(zip(keys, values, strict=True))
        if changes:
            self.imu_mount_draft.update(changes)
            self.session.requests.put(("imu_mount", changes))

    def _draw_actor(self, imgui, frame, running):
        if imgui.begin_tab_bar("actor_io"):
            if imgui.begin_tab_item(f"Input ({len(frame.observations)})")[0]:
                self._draw_pose(imgui, running)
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
                self._draw_pose(imgui, running)
                _draw_table(
                    imgui, "actions", ("#", "Motor / target unit", "Raw", "Target", "Applied"),
                    (
                        (str(row.index), f"{row.name} [{row.unit}]", _number(row.raw), _number(row.target), _number(row.applied))
                        for row in frame.actions
                    ),
                )
                imgui.end_tab_item()
            if imgui.begin_tab_item("Plots")[0]:
                self._draw_plots(imgui)
                imgui.end_tab_item()
            imgui.end_tab_bar()

    def _draw_plots(self, imgui):
        imgui.set_next_item_width(175.0)
        _, self.plot_signal_index = imgui.combo("Signal", self.plot_signal_index, PLOT_SIGNALS)
        signal = PLOT_SIGNALS[self.plot_signal_index]
        samples = self.session.plot_samples()
        if signal == "IMU":
            plots = _imu_plots(samples)
        else:
            motors = self._selected_motors(imgui)
            if not motors:
                imgui.text_disabled("Select a leg or wheel to plot.")
                return
            if signal == "Motor torque":
                samples = tuple(sample for sample in samples if sample.torques is not None)
                if not samples:
                    imgui.text_disabled("Run or step to sample motor torque.")
            plots = self._motor_plots(samples, motors, signal) if samples else ()
        if samples:
            self._draw_plot_grid(imgui, samples, plots)

    def _selected_motors(self, imgui):
        motors = []
        for index, (label, indices) in enumerate(self.plot_groups):
            if index % 2:
                imgui.same_line()
            _, self.plot_enabled[label] = imgui.checkbox(label, self.plot_enabled[label])
            if self.plot_enabled[label]:
                motors.extend(indices)
        return motors

    def _motor_plots(self, samples, motors, signal):
        plots = []
        for index in motors:
            row = samples[-1].actions[index]
            title = row.name.removesuffix("_joint").replace("_", " ").capitalize()
            if signal == "Velocity":
                unit = "rad/s"
                series = (("Velocity", [sample.actions[index].velocity for sample in samples]),)
            elif signal == "Motor torque":
                unit = "N·m"
                series = (("Torque", [sample.torques[index] for sample in samples]),)
            else:
                unit = row.unit
                series = (
                    ("Target", [sample.actions[index].target for sample in samples]),
                    ("Feedback", [sample.actions[index].feedback for sample in samples]),
                )
            plots.append((f"{title}##motor_{index}_{self.plot_signal_index}", unit, series))
        return plots

    def _draw_plot_grid(self, imgui, samples, plots):
        if self._plot_ctx is None:
            self._plot_ctx = implot.create_context()
        implot.set_current_context(self._plot_ctx)

        times = np.asarray([sample.time_s for sample in samples])
        start = max(0.0, times[-1] - self.session.plot_window_s)
        draw_series = implot.plot_line if len(times) > 1 else implot.plot_scatter
        available = imgui.get_content_region_avail()
        columns = min(len(plots), 2) if available.x >= 420 else 1
        visible = imgui.begin_child("plot_history", (0, max(180.0, available.y)))
        if visible and imgui.begin_table("plot_grid", columns, imgui.TableFlags_.sizing_stretch_same):
            for title, unit, series in plots:
                imgui.table_next_column()
                if implot.begin_plot(title, (-1, 170)):
                    implot.setup_axes("Simulation time (s)", unit, implot.AxisFlags_.lock, implot.AxisFlags_.auto_fit)
                    implot.setup_axis_limits(implot.ImAxis_.x1, start, start + self.session.plot_window_s, implot.Cond_.always)
                    for label, values in series:
                        draw_series(label, times, np.asarray(values, dtype=float))
                    implot.end_plot()
            imgui.end_table()
        imgui.end_child()


def attach_panel(viewer, session):
    from genesis.ext.pyrender.overlay.plugin import ImGuiOverlayPlugin

    class ProbeOverlay(ImGuiOverlayPlugin):
        def __init__(self):
            super().__init__()
            self.panel = ProbePanel(session)

        def _render_control_panel(self):
            self.panel.draw(self._imgui)

        def on_close(self):
            self.panel.close()
            super().on_close()

    robot_pos = session.env.robot.get_pos()[0].cpu().numpy()
    width, height = viewer.res
    with viewer.lock:
        # 把机器人移到面板左侧的视图区中心，保留当前观察方向。
        pose = viewer.camera_pose
        depth = (pose[:3, 3] - robot_pos) @ pose[:3, 2]
        shift = depth * tan(radians(viewer.camera_fov) / 2) * (_panel_width(width) + 12) / height
        pose[:3, 3] += shift * pose[:3, 0]
        viewer.set_camera_pose(pose=pose)
    return viewer.add_plugin(ProbeOverlay())
