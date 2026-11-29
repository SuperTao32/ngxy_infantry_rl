"""Genesis 视窗内的 SysID 回放控件和曲线。"""

from dataclasses import replace
from functools import partial
import math

from genesis.ext.pyrender.overlay.plugin import ImGuiOverlayPlugin
from imgui_bundle import implot
import numpy as np


class ReplayPanel(ImGuiOverlayPlugin):
    def __init__(self, replay, paths):
        super().__init__()
        self.replay = replay
        self.paths = paths
        self.snapshot = replay.snapshot()
        self.path = self.snapshot.path
        self.start = self.snapshot.segment.start
        self.end = self.snapshot.segment.end
        self.draft = replay.defaults
        self.loop = False
        self.speed = 1.0
        self.plot_context = None

    def _render_control_panel(self):
        imgui = self._imgui
        if self.plot_context is None:
            self.plot_context = implot.create_context()
        implot.set_current_context(self.plot_context)
        result = self.snapshot
        if result.path != self.path:
            self.path = result.path
            self.start, self.end = result.segment.start, result.segment.end
        self.draw_parameters(imgui)
        self.draw_replay(imgui, result)

    def on_close(self):
        if self.plot_context is not None:
            implot.destroy_context(self.plot_context)
            self.plot_context = None
        super().on_close()

    def draw_parameters(self, imgui):
        view = imgui.get_main_viewport().work_size
        imgui.set_next_window_pos((12, 12), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((395, min(750, view.y - 24)), imgui.Cond_.first_use_ever)
        visible, _ = imgui.begin("Model parameters")
        if visible:
            imgui.separator_text("Joint dynamics")
            joints = []
            if imgui.begin_table("joints", 4, imgui.TableFlags_.row_bg | imgui.TableFlags_.sizing_stretch_same):
                for heading in ("Joint", "Friction", "Damping", "Armature"):
                    imgui.table_setup_column(heading)
                imgui.table_headers_row()
                for name, values in zip(self.replay.joint_names, self.draft.joints, strict=True):
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text_unformatted(name.removeprefix("left_").removesuffix("_joint"))
                    edited = []
                    for column, value in enumerate(values):
                        imgui.table_next_column()
                        imgui.set_next_item_width(-1)
                        edited.append(imgui.input_double(f"##{name}_{column}", value, format="%.5g")[1])
                    joints.append(tuple(edited))
                imgui.end_table()
                self.draft = replace(self.draft, joints=tuple(joints))

            if self.replay.spring_dofs:
                imgui.separator_text("Gas spring")
                spring_labels = (
                    "Preload (N)", "Stiffness (N/m)", "Quadratic (N/m^2)", "Damping (N s/m)", "Max stroke (m)", "Stroke at q=0 (m)",
                )
                spring = tuple(self.number(imgui, label, value) for label, value in zip(spring_labels, self.draft.spring, strict=True))
                self.draft = replace(self.draft, spring=spring)
            imgui.separator_text("Encoder offsets")
            front = self.number(imgui, "Front (rad)", self.draft.offsets[0])
            rear = self.number(imgui, "Rear (rad)", self.draft.offsets[1])
            self.draft = replace(self.draft, offsets=(front, rear))
            if imgui.button("Apply live"):
                self.replay.commands.put(partial(self.replay.apply, self.draft))
            imgui.same_line()
            if imgui.button("Restore defaults"):
                self.draft = self.replay.defaults
        imgui.end()

    @staticmethod
    def number(imgui, label, value, *, width=120, fmt="%.6g"):
        imgui.set_next_item_width(width)
        return imgui.input_double(label, value, format=fmt)[1]

    def draw_replay(self, imgui, result):
        view = imgui.get_main_viewport().work_size
        width = min(720, view.x * 0.52)
        imgui.set_next_window_pos((view.x - width - 12, 12), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((width, min(780, view.y - 24)), imgui.Cond_.first_use_ever)
        visible, _ = imgui.begin("SysID replay")
        if visible:
            self.draw_transport(imgui, result)
            if imgui.begin_table("traces", 2, imgui.TableFlags_.sizing_stretch_same):
                for row, signal in enumerate(("Position (rad)", "Velocity (rad/s)", "Torque input (Nm)")):
                    imgui.table_next_row()
                    for col, channel in enumerate(("Front", "Rear")):
                        imgui.table_next_column()
                        self.draw_trace(result, row, col, f"{channel} {signal}")
                imgui.end_table()
        imgui.end()

    def draw_transport(self, imgui, result):
        imgui.set_next_item_width(-1)
        if imgui.begin_combo("##log", result.path.name):
            for path in self.paths:
                if imgui.selectable(f"{path.name}##{path}", path == result.path)[0] and path != result.path:
                    self.replay.commands.put(partial(self.replay.open, path))
            imgui.end_combo()
        self.start = self.number(imgui, "Start (s)", self.start, width=90, fmt="%.3f")
        imgui.same_line()
        self.end = self.number(imgui, "End (s)", self.end, width=90, fmt="%.3f")
        imgui.same_line()
        if imgui.button("Full log"):
            self.start, self.end = 0.0, result.duration
        if imgui.button("Apply & replay"):
            self.replay.commands.put(partial(self.replay.replay, self.start, self.end, self.draft))
        imgui.same_line()
        if imgui.button("Pause" if result.playing else "Play"):
            self.replay.commands.put(self.replay.toggle_playing)
        imgui.same_line()
        changed, self.loop = imgui.checkbox("Loop", self.loop)
        if changed:
            self.replay.commands.put(partial(setattr, self.replay, "loop", self.loop))
        imgui.same_line()
        imgui.set_next_item_width(72)
        if imgui.begin_combo("##speed", f"{self.speed:g}x"):
            for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
                if imgui.selectable(f"{speed:g}x", speed == self.speed)[0]:
                    self.speed = speed
                    self.replay.commands.put(partial(setattr, self.replay, "speed", speed))
            imgui.end_combo()

        imgui.text_unformatted(f"{result.segment.times[result.index]:.3f} / {result.segment.times[-1]:.3f} s")
        imgui.same_line()
        imgui.text_wrapped(result.message or ("Playing" if result.playing else "Paused"))
        qf, qr, vf, vr = result.rmse
        imgui.text_unformatted(f"RMSE  q {qf:.3f} / {qr:.3f} rad    dq {vf:.2f} / {vr:.2f} rad/s")

    @staticmethod
    def draw_trace(result, row, channel, label):
        segment = result.segment
        times = segment.times
        if not implot.begin_plot(label, (-1, 180)):
            return
        implot.setup_axes("Log time (s)", "", implot.AxisFlags_.lock, implot.AxisFlags_.auto_fit)
        implot.setup_axis_limits(implot.ImAxis_.x1, segment.start, segment.end, implot.Cond_.always)
        implot.setup_legend(implot.Location_.north_east)
        stride = max(1, math.ceil(len(segment.recorded_times) / 2500))
        sampled = slice(None, None, stride)

        def line(name, x, y, color):
            style = implot.Spec()
            style.line_color = color
            style.line_weight = 1.5
            implot.plot_line(name, np.ascontiguousarray(x), y.copy(), style)

        column = row * 2 + channel
        line("Measured", segment.recorded_times[sampled], segment.recorded[sampled, column], (0.67, 0.77, 0.88, 1))
        if row < 2:
            count = result.index + 1
            history = np.r_[np.arange(0, count - 1, max(1, math.ceil(count / 2500))), count - 1]
            line("Genesis", times[history], result.history[history, column], (0.28, 0.81, 0.68, 1))
        implot.plot_inf_lines("##cursor", times[result.index:result.index + 1])
        implot.end_plot()
