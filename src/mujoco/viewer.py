"""在 MuJoCo 画面旁显示现有的 Actor Probe 面板。"""

from time import monotonic

from imgui_bundle import hello_imgui, imgui
import mujoco

from tools.actor_probe.panel import ProbePanel, _panel_width


_COMMAND_KEYS = (
    ("lin_vel_range", 0.5, (imgui.Key.up_arrow, imgui.Key.w), (imgui.Key.down_arrow, imgui.Key.s)),
    ("ang_vel_range", 0.5, (imgui.Key.left_arrow, imgui.Key.a), (imgui.Key.right_arrow, imgui.Key.d)),
    ("base_height_range", 0.05, (imgui.Key.page_up,), (imgui.Key.page_down,)),
)


class MujocoViewer:
    def __init__(self, session, step_limit, *, command_ranges):
        self.session = session
        self.step_limit = step_limit
        self.command_ranges = command_ranges
        self.panel = ProbePanel(session)
        self.env = session.env
        self.scene = mujoco.MjvScene(self.env.model, maxgeom=max(1000, self.env.model.ngeom))
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.env.model, self.camera)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 135.0, -22.0, 1.65
        if self.env.scene == "rmuc2027":
            self.camera.azimuth, self.camera.elevation = 25.0, -28.0
        self._focus_robot()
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

    def _focus_robot(self):
        self.follow_robot = True
        self.last_base_pos = self.env.data.xpos[self.env.base].copy()
        self.camera.lookat[:] = self.last_base_pos
        self.camera.lookat[2] += 0.14

    def _toggle_follow(self):
        if self.follow_robot:
            self.follow_robot = False
        else:
            self._focus_robot()

    def _draw_camera_controls(self):
        view = imgui.get_main_viewport()
        x, y = view.work_pos
        imgui.set_next_window_pos((x + 10, y + 10))
        imgui.set_next_window_bg_alpha(0.75)
        flags = imgui.WindowFlags_
        visible, _ = imgui.begin(
            "##camera", flags=flags.no_decoration | flags.no_move | flags.always_auto_resize | flags.no_focus_on_appearing,
        )
        if visible:
            changed, _ = imgui.checkbox("Follow robot (F)", self.follow_robot)
            if changed:
                self._toggle_follow()
            imgui.same_line()
            if imgui.button("Recenter (Enter)"):
                self._focus_robot()
        imgui.end()

    def _handle_keyboard(self):
        io = imgui.get_io()
        if io.want_capture_keyboard or io.want_text_input or io.key_ctrl or io.key_alt or io.key_super:
            return

        def pressed(key):
            return imgui.is_key_pressed(key, repeat=False)

        if pressed(imgui.Key.enter):
            self._focus_robot()
        elif pressed(imgui.Key.f):
            self._toggle_follow()

        session = self.session
        if pressed(imgui.Key.backspace):
            session.requests.put(("reset", self.panel.reset_options[self.panel.reset_index]))
            return

        command = list(session.command)
        for axis, (name, step, increase, decrease) in enumerate(_COMMAND_KEYS):
            direction = any(map(pressed, increase)) - any(map(pressed, decrease))
            if direction:
                low, high = self.command_ranges[name]
                command[axis] = min(max(command[axis] + direction * step, low), high)
        if pressed(imgui.Key.space):
            command[:2] = [0.0, 0.0]
        if tuple(command) != session.command:
            session.requests.put(("command", tuple(command)))
        if pressed(imgui.Key.p):
            session.requests.put(("run", not session.running))
        elif pressed(imgui.Key.n) and not session.running:
            session.requests.put(("step", None))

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
            self._handle_keyboard()
            session.update(run_steps=run_steps)
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            session.error = str(exc)
            session.running = False
            if self.step_limit is not None:
                raise
        self._draw_camera_controls()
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
        if self.follow_robot:
            base = self.env.data.xpos[self.env.base]
            self.camera.lookat[:] += base - self.last_base_pos
            self.last_base_pos[:] = base
        self._move_camera(view, width, height)
        mujoco.mjv_updateScene(
            self.env.model, self.env.data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene,
        )
        mujoco.mjr_render(mujoco.MjrRect(0, 0, int(width * scale.x), int(height * scale.y)), self.scene, self.context)

    def _move_camera(self, view, width, height):
        io = imgui.get_io()
        x, y = view.work_pos
        # 背景渲染时 ImGui 的默认裁剪区只覆盖画面的一角，直接用场景边界判断。
        if io.want_capture_mouse or not imgui.is_mouse_hovering_rect((x, y), (x + width, y + height), clip=False):
            return
        mouse = mujoco.mjtMouse
        delta_x, delta_y = io.mouse_delta.x / height, io.mouse_delta.y / height
        if imgui.is_mouse_dragging(imgui.MouseButton_.left):
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_ROTATE_V, delta_x, delta_y, self.scene, self.camera)
        if imgui.is_mouse_dragging(imgui.MouseButton_.right):
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_MOVE_V, delta_x, delta_y, self.scene, self.camera)
        if io.mouse_wheel:
            mujoco.mjv_moveCamera(self.env.model, mouse.mjMOUSE_ZOOM, 0.0, 0.05 * io.mouse_wheel, self.scene, self.camera)


def show(session, step_limit=None, *, command_ranges):
    viewer = MujocoViewer(session, step_limit, command_ranges=command_ranges)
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
