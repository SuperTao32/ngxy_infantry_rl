"""在 MuJoCo 画面旁显示现有的 Actor Probe 面板。"""

from time import monotonic

from imgui_bundle import hello_imgui, imgui
import mujoco

from tools.actor_probe.panel import ProbePanel, _panel_width


class MujocoViewer:
    def __init__(self, session, step_limit):
        self.session = session
        self.step_limit = step_limit
        self.panel = ProbePanel(session)
        self.env = session.env
        self.scene = mujoco.MjvScene(self.env.model, maxgeom=max(1000, self.env.model.ngeom))
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.env.model, self.camera)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 135.0, -22.0, 1.65
        if self.env.scene == "rmuc2027":
            self.camera.azimuth, self.camera.elevation = 25.0, -28.0
        self.camera.lookat[:] = self.env.data.xpos[self.env.base]
        self.camera.lookat[2] += 0.14
        self.last_base_xy = self.env.data.xpos[self.env.base, :2].copy()
        self.options = mujoco.MjvOption()
        self.context = None
        self.last_tick = monotonic()
        self.accumulated_time = 0.0
        session.running = step_limit is not None

    def init_render(self):
        self.context = mujoco.MjrContext(self.env.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)

    def close(self):
        self.panel.close()
        if self.context is not None:
            self.context.free()
            self.context = None

    def draw(self):
        now = monotonic()
        session = self.session
        elapsed = min(now - self.last_tick, 0.1)
        self.last_tick = now
        self.accumulated_time = self.accumulated_time + elapsed if session.running else 0.0
        run_steps = int(self.accumulated_time / self.env.dt)
        self.accumulated_time -= run_steps * self.env.dt
        if self.step_limit is not None:
            run_steps = min(run_steps, self.step_limit - session.steps)
        try:
            session.update(run_steps=run_steps)
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            session.error = str(exc)
            session.running = False
            if self.step_limit is not None:
                raise
        self.panel.draw(imgui, dock_right=True)
        if self.step_limit is not None and session.steps >= self.step_limit:
            hello_imgui.get_runner_params().app_shall_exit = True

    def render(self):
        view = imgui.get_main_viewport()
        scale = imgui.get_io().display_framebuffer_scale
        width = view.work_size.x - _panel_width(view.work_size.x)
        height = view.work_size.y
        if width <= 0 or height <= 0:
            return
        base_xy = self.env.data.xpos[self.env.base, :2]
        self.camera.lookat[:2] += base_xy - self.last_base_xy
        self.last_base_xy[:] = base_xy
        self._move_camera(view, width, height)
        mujoco.mjv_updateScene(
            self.env.model, self.env.data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene,
        )
        mujoco.mjr_render(mujoco.MjrRect(0, 0, int(width * scale.x), int(height * scale.y)), self.scene, self.context)

    def _move_camera(self, view, width, height):
        io = imgui.get_io()
        x, y = view.work_pos
        if io.want_capture_mouse or not imgui.is_mouse_hovering_rect((x, y), (x + width, y + height)):
            return
        mouse = mujoco.mjtMouse
        delta_x, delta_y = io.mouse_delta.x / height, io.mouse_delta.y / height
        if imgui.is_mouse_dragging(imgui.MouseButton_.left):
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_ROTATE_V, delta_x, delta_y, self.scene, self.camera)
        if imgui.is_mouse_dragging(imgui.MouseButton_.right):
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_MOVE_V, delta_x, delta_y, self.scene, self.camera)
        if io.mouse_wheel:
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_ZOOM, 0.0, -0.05 * io.mouse_wheel, self.scene, self.camera)


def show(session, step_limit=None):
    viewer = MujocoViewer(session, step_limit)
    runner = hello_imgui.RunnerParams()
    runner.ini_disable = True
    runner.app_window_params.window_title = "MuJoCo Sim2Sim · Actor Probe"
    runner.app_window_params.window_geometry.size = (1440, 900)
    runner.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
    runner.renderer_backend_type = hello_imgui.RendererBackendType.open_gl3
    # MuJoCo 的场景和 ImGui 面板在同一个 OpenGL 兼容上下文中渲染。
    runner.renderer_backend_options.open_gl_options = hello_imgui.OpenGlOptions(
        glsl_version="120", major_version=2, minor_version=1, use_core_profile=False, use_forward_compat=False,
    )
    runner.fps_idling.fps_idle = 30
    runner.fps_idling.fps_max = 60
    initialized = False

    def init_render():
        nonlocal initialized
        viewer.init_render()
        initialized = True

    runner.callbacks.post_init = init_render
    runner.callbacks.custom_background = viewer.render
    runner.callbacks.show_gui = viewer.draw
    runner.callbacks.before_exit = viewer.close
    try:
        hello_imgui.run(runner)
    except RuntimeError as exc:
        if not initialized:
            raise RuntimeError("无法打开 MuJoCo 窗口，请检查桌面显示和 OpenGL 环境，或使用 --no-vis") from exc
        raise
