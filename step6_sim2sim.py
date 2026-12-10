"""Step 6b (on your PC): the brain trained on Colab drives the G1 in plain MuJoCo (CPU).

This is "sim2sim": trained in one simulator (MJX on GPU) and tested in another (MuJoCo C on CPU).
It needs no JAX, no Brax and no GPU: just mujoco + numpy (+ onnxruntime if you use --onnx).

Usage:
    python step6_sim2sim.py              # interactive viewer, driven with the keyboard
    python step6_sim2sim.py --onnx       # same, but using policy_g1.onnx
    python step6_sim2sim.py --test       # no window: fixed 10 s script and a summary
    python step6_sim2sim.py --video      # like --test, and also saves media/g1_sim2sim.gif
                                         #   and media/velocity_tracking_cpu.png

Viewer keys (click the window first):
    up / down arrow      : more / less forward speed
    left / right arrow   : turn left / right
    J / L                : side step left / right
    SPACE                : stop (everything to zero)
    Double-click the robot, then Ctrl + right-drag: push it!
"""
import argparse
import os
import time

import mujoco
import numpy as np

from step6_export import numpy_policy

SCENE = "models/g1_playground/scene_mjx_feetonly_flat_terrain.xml"
CTRL_DT = 0.02        # the policy decides every 0.02 s (50 times per second)
ACTION_SCALE = 0.5    # action (-1..1) * 0.5 rad = how far it moves from the default pose
GAIT_FREQ = 1.25      # steps per second of the gait "clock" (in training: 1.25-1.5)
SCRIPT = [(3.0, [0.5, 0, 0]), (3.0, [0.5, 0, 0.8]), (2.0, [0, 0.3, 0]), (2.0, [0, 0, 0])]


class Controller:
    """Does on the CPU exactly what the Playground environment did on every step."""

    def __init__(self, model, use_onnx):
        self.m = model
        self.n_sub = int(round(CTRL_DT / model.opt.timestep))  # 0.02 / 0.002 = 10 substeps
        self.default_pose = model.key("knees_bent").qpos[7:].copy()
        self.imu = model.site("imu_in_pelvis").id
        self.s_vel = self._sensor("local_linvel_pelvis")
        self.s_gyro = self._sensor("gyro_pelvis")
        if use_onnx:
            import onnxruntime as ort
            session = ort.InferenceSession("policy_g1.onnx")
            self.policy = lambda o: session.run(None, {"obs": o[None].astype(np.float32)})[0][0]
        else:
            weights = dict(np.load("policy_g1.npz"))
            self.policy = lambda o: numpy_policy(weights, o)
        self.command = np.zeros(3)

    def _sensor(self, name):
        s = self.m.sensor(name)
        return slice(s.adr[0], s.adr[0] + s.dim[0])

    def reset(self, d):
        mujoco.mj_resetDataKeyframe(self.m, d, self.m.key("knees_bent").id)
        d.ctrl[:] = self.default_pose
        mujoco.mj_forward(self.m, d)
        self.last_action = np.zeros(self.m.nu)
        self.phase = np.array([0.0, np.pi])  # left and right foot, half a cycle apart

    def observe(self, d):
        """The 103 things the robot "feels" (same as in training, without noise)."""
        gravity = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate([
            d.sensordata[self.s_vel],          # 3  pelvis velocity
            d.sensordata[self.s_gyro],         # 3  gyroscope
            gravity,                           # 3  which way is "down"
            self.command,                      # 3  the joystick command
            d.qpos[7:] - self.default_pose,    # 29 joint angles
            d.qvel[6:],                        # 29 joint velocities
            self.last_action,                  # 29 what it did in the previous step
            np.cos(self.phase), np.sin(self.phase),  # 4 gait clock
        ]).astype(np.float32)

    def step(self, d):
        """One control step: observe -> decide -> drive the motors for 0.02 s."""
        action = self.policy(self.observe(d))
        d.ctrl[:] = self.default_pose + ACTION_SCALE * action
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, d)
        self.last_action = action
        self.phase = np.fmod(self.phase + 2 * np.pi * CTRL_DT * GAIT_FREQ + np.pi, 2 * np.pi) - np.pi

    def fallen(self, d):
        return d.qpos[2] < 0.4  # pelvis too low


def test(ctrl, d, video=False):
    ctrl.reset(d)
    falls, frames, n = 0, [], 0
    log_cmd, log_real = [], []
    if video:
        camera = mujoco.Renderer(ctrl.m, height=270, width=360)
    for seconds, cmd in SCRIPT:
        ctrl.command = np.array(cmd, float)
        vels = []
        for _ in range(int(seconds / CTRL_DT)):
            ctrl.step(d)
            real = [*d.sensordata[ctrl.s_vel][:2], d.sensordata[ctrl.s_gyro][2]]
            vels.append(real)
            log_cmd.append(cmd)
            log_real.append(real)
            if video and n % 3 == 0:  # ~17 frames per second
                camera.update_scene(d, camera="track")
                frames.append(camera.render())
            n += 1
            if ctrl.fallen(d):
                falls += 1
                ctrl.reset(d)
        v = np.mean(vels[len(vels) // 2:], axis=0)  # mean of the 2nd half (it has reacted)
        print(f"commanded {cmd}  ->  actual [{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}]")
    print(f"10 s simulated on the CPU, falls: {falls}")
    if video:
        save_media(frames, np.array(log_cmd, float), np.array(log_real))


def save_media(frames, commanded, actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    os.makedirs("media", exist_ok=True)
    images = [Image.fromarray(f).quantize(colors=64) for f in frames]
    images[0].save("media/g1_sim2sim.gif", save_all=True, append_images=images[1:],
                   duration=60, loop=0, optimize=True)
    print("Saved: media/g1_sim2sim.gif")

    t = np.arange(len(commanded)) * CTRL_DT
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for k, label in enumerate(["forward (m/s)", "lateral (m/s)", "turn (rad/s)"]):
        axes[k].plot(t, commanded[:, k], "k--", label="commanded (joystick)")
        axes[k].plot(t, actual[:, k], label="actual (robot)")
        axes[k].set_ylabel(label)
        axes[k].grid(alpha=0.3)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Joystick tracking in MuJoCo CPU (sim2sim)")
    fig.tight_layout()
    fig.savefig("media/velocity_tracking_cpu.png", dpi=100)
    print("Saved: media/velocity_tracking_cpu.png")


def viewer(ctrl, d):
    import mujoco.viewer

    def key(code):
        c = ctrl.command
        if code == 265: c[0] = min(c[0] + 0.1, 1.0)     # up arrow
        elif code == 264: c[0] = max(c[0] - 0.1, -1.0)  # down arrow
        elif code == 263: c[2] = min(c[2] + 0.2, 1.0)   # left arrow
        elif code == 262: c[2] = max(c[2] - 0.2, -1.0)  # right arrow
        elif code == ord("J"): c[1] = min(c[1] + 0.1, 0.5)
        elif code == ord("L"): c[1] = max(c[1] - 0.1, -0.5)
        elif code == ord(" "): c[:] = 0
        else: return
        print(f"command: forward {c[0]:+.1f} m/s, lateral {c[1]:+.1f} m/s, turn {c[2]:+.1f} rad/s")

    ctrl.reset(d)
    with mujoco.viewer.launch_passive(ctrl.m, d, key_callback=key) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = ctrl.m.body("pelvis").id
        v.cam.distance = 3.0
        while v.is_running():
            start = time.time()
            with v.lock():
                ctrl.step(d)
                if ctrl.fallen(d):
                    print("It fell! Resetting...")
                    ctrl.reset(d)
            v.sync()
            time.sleep(max(0.0, CTRL_DT - (time.time() - start)))  # run in real time


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", action="store_true", help="use policy_g1.onnx instead of the .npz")
    p.add_argument("--test", action="store_true", help="no window: fixed 10 s script")
    p.add_argument("--video", action="store_true", help="like --test, and save a GIF and a plot")
    args = p.parse_args()
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    ctrl = Controller(model, args.onnx)
    if args.test or args.video:
        test(ctrl, data, video=args.video)
    else:
        viewer(ctrl, data)
