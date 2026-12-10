"""在同一个窗口显示 MuJoCo 回放画面、实测曲线和回放控件。"""

import time

from imgui_bundle import hello_imgui, imgui, immapp, implot
import mujoco
import numpy as np

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


class ReplayPanel:
    def __init__(self, replay, paths, result):
        self.replay = replay
        self.paths = paths
        self.model = replay.model
        self.data = mujoco.MjData(self.model)
        self.scene = mujoco.MjvScene(self.model, maxgeom=max(1000, self.model.ngeom))
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.context = None
        self.playing = False
        self.loop = False
        self.speed = 1.0
        self.values = result.params.copy()
        self.set_result(result)
        self.update_pose()
        self.frame_camera()

    def set_result(self, result):
        self.result = result
        self.start, self.end = result.start, result.end
        self.cursor = result.start
        self.frame = -1
        self.last_tick = time.monotonic()
        self.error = ""
        self.rmse = result.rmse
        self.measured = np.ascontiguousarray(result.measured.T)
        self.simulated = np.ascontiguousarray(result.simulated.T)
        first = max(0, np.searchsorted(result.reference_times, result.start) - 1)
        last = np.searchsorted(result.reference_times, result.end, side="right") + 1
        self.reference_times = result.reference_times[first:last]
        self.references = np.ascontiguousarray(result.references[first:last].T)

    def load(self, path, start=0.0, end=None):
        try:
            result = self.replay.run(path, start, end, self.values)
        except (OSError, ValueError, RuntimeError, mujoco.FatalError) as exc:
            self.playing = False
            self.error = str(exc)
            return
        self.set_result(result)
        self.playing = True

    def tick(self):
        now = time.monotonic()
        elapsed = now - self.last_tick
        self.last_tick = now
        if not self.playing:
            return
        if not np.isfinite(self.speed) or self.speed <= 0:
            self.error = "Playback speed must be positive and finite."
            self.playing = False
            return
        self.cursor += elapsed * self.speed
        if self.cursor >= self.result.end:
            if self.loop:
                duration = self.result.end - self.result.start
                self.cursor = self.result.start + (self.cursor - self.result.start) % duration
            else:
                self.cursor = self.result.end
                self.playing = False

    def update_pose(self):
        index = np.searchsorted(self.result.times, self.cursor + 1e-9, side="right") - 1
        if index != self.frame:
            mujoco.mj_setState(self.model, self.data, self.result.states[index], STATE)
            mujoco.mj_fwdPosition(self.model, self.data)
            self.frame = index

    def frame_camera(self):
        mujoco.mjv_defaultFreeCamera(self.model, self.camera)
        self.camera.azimuth = 45
        self.camera.elevation = -20
        # 悬空模型的默认统计范围可能偏离可见连杆，按首帧的几何体居中。
        robot_geoms = self.model.geom_bodyid != 0
        if robot_geoms.any():
            centers = self.data.geom_xpos[robot_geoms]
            radii = self.model.geom_rbound[robot_geoms, None]
            lower = (centers - radii).min(axis=0)
            upper = (centers + radii).max(axis=0)
            self.camera.lookat[:] = (lower + upper) / 2
            self.camera.distance = max(1.8 * (upper - lower).max(), self.model.vis.map.znear * self.model.stat.extent * 2)

    def init_render(self):
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)

    @staticmethod
    def scene_width(view):
        return view.size.x - min(650, view.size.x * 0.55)

    def render(self):
        view = imgui.get_main_viewport()
        scale = imgui.get_io().display_framebuffer_scale
        width = int(self.scene_width(view) * scale.x)
        height = int(view.size.y * scale.y)
        if width <= 0 or height <= 0:
            return
        self.update_pose()
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)

    def move_camera(self, view, width):
        io = imgui.get_io()
        if io.want_capture_mouse or not imgui.is_mouse_hovering_rect(view.pos, (view.pos.x + width, view.pos.y + view.size.y)):
            return
        height = max(1, view.size.y)
        mouse = mujoco.mjtMouse
        if imgui.is_mouse_dragging(imgui.MouseButton_.left):
            mujoco.mjv_moveCamera(self.model, mouse.mjMOUSE_ROTATE_V, io.mouse_delta.x / height, io.mouse_delta.y / height,
                                 self.scene, self.camera)
        if imgui.is_mouse_dragging(imgui.MouseButton_.right):
            mujoco.mjv_moveCamera(self.model, mouse.mjMOUSE_MOVE_V, io.mouse_delta.x / height, io.mouse_delta.y / height,
                                 self.scene, self.camera)
        if io.mouse_wheel:
            mujoco.mjv_moveCamera(self.model, mouse.mjMOUSE_ZOOM, 0, -0.05 * io.mouse_wheel, self.scene, self.camera)

    def draw(self):
        view = imgui.get_main_viewport()
        width = self.scene_width(view)
        self.tick()
        self.move_camera(view, width)
        imgui.set_next_window_pos((view.pos.x + width, view.pos.y))
        imgui.set_next_window_size((view.size.x - width, view.size.y))
        flags = imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_collapse
        imgui.begin("SysID replay", flags=flags)
        self.draw_controls()
        self.draw_plots()
        imgui.end()

    @staticmethod
    def number(label, value, width=110):
        imgui.set_next_item_width(width)
        return imgui.input_double(label, value, format="%.9g")[1]

    def draw_controls(self):
        imgui.set_next_item_width(-1)
        if imgui.begin_combo("##log", self.result.path.name):
            for path in self.paths:
                selected = path == self.result.path
                if imgui.selectable(f"{path.name}##{path}", selected)[0] and not selected:
                    self.load(path)
            imgui.end_combo()
        self.start = self.number("Start (s)", self.start)
        imgui.same_line()
        self.end = self.number("End (s)", self.end)
        if imgui.button("Pause" if self.playing else "Play"):
            self.error = ""
            self.playing = not self.playing
            if self.playing and self.cursor >= self.result.end:
                self.cursor = self.result.start
        imgui.same_line()
        _, self.loop = imgui.checkbox("Loop", self.loop)
        imgui.same_line()
        self.speed = self.number("Speed (x)", self.speed, width=66)
        if imgui.button("Apply & replay"):
            self.load(self.result.path, self.start, self.end)
        imgui.same_line()
        if imgui.button("Full log"):
            self.load(self.result.path)
        if imgui.collapsing_header("Model parameters"):
            for i, name in enumerate(self.replay.params.keys()):
                self.values[i] = self.number(name, self.values[i])
        imgui.text_unformatted(f"{self.cursor:.3f} / {self.result.end:.3f} s")
        if self.error:
            imgui.text_wrapped(self.error)
        imgui.text_disabled("Drag to orbit, right-drag to pan, scroll to zoom")

    def draw_plots(self):
        rows = len(self.result.signals) // 2
        height = max(165, (imgui.get_content_region_avail().y - 8 * rows) / rows)
        cursor = np.array([self.cursor])
        if imgui.begin_table("traces", 2, imgui.TableFlags_.sizing_stretch_same):
            for i, (name, rmse) in enumerate(zip(self.result.signals, self.rmse, strict=True)):
                imgui.table_next_column()
                unit = "rad" if name.endswith("_qpos") else "rad/s"
                title = f"{name.replace('_joint_', ' ')}  |  RMSE {rmse:.3g}"
                if implot.begin_plot(title, (-1, height)):
                    implot.setup_axes("Time (s)", unit, implot.AxisFlags_.lock, implot.AxisFlags_.auto_fit)
                    implot.setup_axis_limits(implot.ImAxis_.x1, self.result.start, self.result.end, implot.Cond_.always)
                    implot.plot_line("Measured", self.result.measured_times, self.measured[i])
                    implot.plot_line("MuJoCo", self.result.measured_times, self.simulated[i])
                    if i < len(self.references):
                        implot.plot_line("Reference", self.reference_times, self.references[i])
                    implot.plot_inf_lines("##cursor", cursor)
                    implot.end_plot()
            imgui.end_table()


def show_replay(replay, paths, result):
    panel = ReplayPanel(replay, paths, result)
    runner = hello_imgui.RunnerParams()
    runner.ini_disable = True
    runner.app_window_params.window_title = "SysID replay"
    runner.app_window_params.window_geometry.size = (1440, 900)
    runner.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
    runner.renderer_backend_type = hello_imgui.RendererBackendType.open_gl3
    # MuJoCo 的原生渲染器需要兼容模式，在同一个 OpenGL 上下文中绘制画面和控件。
    runner.renderer_backend_options.open_gl_options = hello_imgui.OpenGlOptions(
        glsl_version="120", major_version=2, minor_version=1, use_core_profile=False, use_forward_compat=False,
    )
    runner.fps_idling.fps_idle = 30
    runner.fps_idling.fps_max = 60
    runner.callbacks.post_init = panel.init_render
    runner.callbacks.custom_background = panel.render
    runner.callbacks.show_gui = panel.draw
    runner.callbacks.before_exit = lambda: panel.context.free()
    addons = immapp.AddOnsParams()
    addons.with_implot = True
    try:
        immapp.run(runner, addons)
    except RuntimeError as exc:
        if panel.context is None:
            raise RuntimeError("无法打开仿真窗口，请检查桌面显示和 OpenGL 环境。无窗口回放可使用 --no-vis") from exc
        raise
