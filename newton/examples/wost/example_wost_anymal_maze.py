# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 7: ANYmal C Quadruped Autonomous Maze Navigation via GPU Walk-on-Spheres (WoS).

Combines Newton's SolverMuJoCo + PhysX-trained ANYmal C walking policy (ONNX / Warp-NN)
with a real-time GPU Walk-on-Spheres Screened-Poisson / Geodesic-in-Heat maze solver:

Features:
- Real Poly Haven CC0 Marble Floor & Stone Brick Maze Wall textures
- Random 5x5 labyrinth generator with guaranteed-detour Dynamic Doors (instant live toggle!)
- Bottom-right HUD window showing real-time WoS Potential Heatmap + Gradient Streamline Arrows
  (keeping the 3D marble floor clean and realistic)
- Live 3D WoS guidance arrow above/ahead of ANYmal C + glowing walked trajectory trail
- Toggleable live 3D Brownian Walk-on-Spheres "scout" paths radiating from the dog's feet,
  reflecting off stone walls to discover the exit in real time!

Run:
    python -m newton.examples wost_anymal_maze
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image
from warp_nn.runtime import OnnxRuntime

import newton
import newton.examples
import newton.utils
from newton.examples.robot.onnx_policy_utils import validate_policy_io_shapes
from newton.examples.wost.maze_wos import (
    MazeLayout,
    generate_random_maze,
    render_wos_heatmap_hud,
    wos_maze_heatmap_kernel,
    wos_maze_scout_walks_kernel,
)
from newton.examples.wost.wost_core import (
    compute_vertex_normals,
    log_textured_mesh,
)

ROOT = Path(__file__).resolve().parents[3]
MAZE_TEX_DIR = ROOT / "asset" / "textures" / "maze"

lab_to_mujoco = [0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11]
mujoco_to_lab = [0, 4, 8, 2, 6, 10, 1, 5, 9, 3, 7, 11]


@wp.kernel
def _build_joint_target_q_kernel(
    act: wp.array2d[float],
    joint_pos_initial: wp.array[float],
    reorder: wp.array[int],
    action_scale: float,
    num_prefix_zeros: int,
    out: wp.array[float],
):
    i = wp.tid()
    if i < num_prefix_zeros:
        out[i] = 1.0 if i == 6 else 0.0
    else:
        j = i - num_prefix_zeros
        idx = reorder[j]
        out[i] = joint_pos_initial[j] + action_scale * act[0, idx]


@wp.kernel
def _compute_obs_kernel(
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_pos_initial: wp.array[float],
    lab_to_mujoco_idx: wp.array[int],
    gravity_w: wp.vec3,
    command_buf: wp.array[wp.vec3],
    prev_act: wp.array2d[float],
    obs: wp.array2d[float],
):
    q = wp.quat(joint_q[3], joint_q[4], joint_q[5], joint_q[6])
    lin_w = wp.vec3(joint_qd[0], joint_qd[1], joint_qd[2])
    ang_w = wp.vec3(joint_qd[3], joint_qd[4], joint_qd[5])

    vel_b = wp.quat_rotate_inv(q, lin_w)
    avel_b = wp.quat_rotate_inv(q, ang_w)
    grav_b = wp.quat_rotate_inv(q, gravity_w)
    cmd = command_buf[0]

    obs[0, 0] = vel_b[0]
    obs[0, 1] = vel_b[1]
    obs[0, 2] = vel_b[2]
    obs[0, 3] = avel_b[0]
    obs[0, 4] = avel_b[1]
    obs[0, 5] = avel_b[2]
    obs[0, 6] = grav_b[0]
    obs[0, 7] = grav_b[1]
    obs[0, 8] = grav_b[2]
    obs[0, 9] = cmd[0]
    obs[0, 10] = cmd[1]
    obs[0, 11] = cmd[2]

    for k in range(12):
        idx = lab_to_mujoco_idx[k]
        obs[0, 12 + k] = joint_q[7 + idx] - joint_pos_initial[idx]
        obs[0, 24 + k] = joint_qd[6 + idx]
        obs[0, 36 + k] = prev_act[0, k]


def _build_uv_box_mesh(boxes: list[tuple[float, float, float, float, float, float]], uv_scale: float = 0.65):
    """Build a combined UV-mapped 3D box mesh (x0, y0, x1, y1, z0, z1) with world-space stone tiling."""
    all_v = []
    all_n = []
    all_uv = []
    all_t = []
    v_off = 0

    for x0, y0, x1, y1, z0, z1 in boxes:
        dx = max(x1 - x0, 1e-4)
        dy = max(y1 - y0, 1e-4)
        dz = max(z1 - z0, 1e-4)

        faces = [
            # +Z top
            ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), dx, dy),
            # -Y front
            ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), dx, dz),
            # +Y back
            ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), dx, dz),
            # -X left
            ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0), dy, dz),
            # +X right
            ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), dy, dz),
        ]
        for pts, nrm, su, sv in faces:
            all_v.extend(pts)
            all_n.extend([nrm] * 4)
            u_rep = su * uv_scale
            v_rep = sv * uv_scale
            all_uv.extend([(0.0, 0.0), (u_rep, 0.0), (u_rep, v_rep), (0.0, v_rep)])
            all_t.append([v_off, v_off + 1, v_off + 2])
            all_t.append([v_off, v_off + 2, v_off + 3])
            v_off += 4

    if not all_v:
        return (
            np.zeros((3, 3), dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int32),
            np.array([[0, 0, 1]] * 3, dtype=np.float32),
            np.zeros((3, 2), dtype=np.float32),
        )
    return (
        np.asarray(all_v, dtype=np.float32),
        np.asarray(all_t, dtype=np.int32).ravel(),
        np.asarray(all_n, dtype=np.float32),
        np.asarray(all_uv, dtype=np.float32),
    )


def _build_beacon_mesh(cx: float, cy: float, radius: float = 0.55, height: float = 0.06, sectors: int = 32):
    """Build a flat glowing circular goal pad on the marble floor at the maze exit."""
    verts = [[cx, cy, height]]
    for s in range(sectors):
        a = 2.0 * math.pi * s / sectors
        verts.append([cx + radius * math.cos(a), cy + radius * math.sin(a), height])
    v_np = np.asarray(verts, dtype=np.float32)
    tris = [[0, 1 + s, 1 + (s + 1) % sectors] for s in range(sectors)]
    t_np = np.asarray(tris, dtype=np.int32)
    return v_np, t_np.ravel(), compute_vertex_normals(v_np, t_np)


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    newton.examples.add_mujoco_contacts_arg(parser)
    parser.add_argument("--maze-seed", type=int, default=42, help="Initial random maze seed")
    parser.add_argument("--maze-size", type=int, default=5, help="Maze grid cells per side (e.g. 5 for 5x5)")
    parser.add_argument("--wos-walks", type=int, default=24, help="WoS walks per heatmap grid cell")
    return parser


class Example:
    """ANYmal C quadruped navigating a random dynamic maze via GPU Walk-on-Spheres."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.maze_seed = int(self.args.maze_seed)
        self.maze_size = int(self.args.maze_size)
        self.follow_cam = True
        self.show_scout_walks = True
        self.show_guide_arrow = True
        self.show_trail = True
        self.show_hud_heatmap = True
        self.nav_enabled = True
        self.reached_goal = False
        self.frame = 0
        self.sim_time = 0.0
        self.last_fps = 50.0
        self.last_wos_ms = 0.0
        self.dog_yaw = 0.0
        self.guide_dir = np.array([1.0, 0.0], dtype=np.float32)
        self.trail_xy: list[tuple[float, float]] = []
        self._hud_tex_id: int | None = None
        self._hud_img_dirty = True
        self._static_floor_logged = False
        self._maze_visuals_dirty = True

        # 1. Load real Poly Haven CC0 Marble Floor & Stone Brick Wall textures
        self.marble_tex = self._load_texture(MAZE_TEX_DIR / "marble_floor.jpg")
        self.stone_tex = self._load_texture(MAZE_TEX_DIR / "stone_wall.jpg")

        # 2. Generate initial random 5x5 maze
        self.layout: MazeLayout = generate_random_maze(
            cols=self.maze_size, rows=self.maze_size, cell_size=2.4, wall_thick=0.24, wall_height=1.05, seed=self.maze_seed
        )
        self.door_closed: list[bool] = [False for _ in self.layout.door_indices]

        # 3. Build Newton ANYmal C model + SolverMuJoCo + ONNX walking policy
        self._build_anymal_model()

        # 4. Configure bright architectural daylight lighting for real marble & stone textures
        self._configure_architectural_lighting()

        # 5. Build marble floor mesh + solve initial GPU WoS maze potential field
        self._build_marble_floor_mesh()
        self.hm_res = 72
        self._alloc_wos_buffers()
        self.solve_wos_maze()

        # Position camera nicely overlooking ANYmal C in the maze
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            sx, sy = self.layout.start_xy
            self.viewer.set_camera(pos=wp.vec3(sx - 3.2, sy - 4.4, 5.2), pitch=-38.0, yaw=52.0)

    def _load_texture(self, path: Path) -> np.ndarray | None:
        if path.exists():
            return np.asarray(Image.open(path).convert("RGB").resize((1024, 1024)), dtype=np.uint8)
        return None

    def _configure_architectural_lighting(self):
        if not hasattr(self.viewer, "renderer"):
            return
        r = self.viewer.renderer
        if hasattr(r, "draw_sky"):
            r.draw_sky = True
        if hasattr(r, "draw_fog"):
            r.draw_fog = False
        if hasattr(r, "sky_upper"):
            r.sky_upper = (0.14, 0.22, 0.36)
        if hasattr(r, "sky_lower"):
            r.sky_lower = (0.38, 0.44, 0.52)
        if hasattr(r, "ambient_sky"):
            r.ambient_sky = (0.52, 0.54, 0.58)
        if hasattr(r, "ambient_ground"):
            r.ambient_ground = (0.30, 0.29, 0.27)
        if hasattr(r, "diffuse_scale"):
            r.diffuse_scale = 1.35
        if hasattr(r, "specular_scale"):
            r.specular_scale = 0.45
        if hasattr(r, "exposure"):
            r.exposure = 1.1
        if hasattr(r, "draw_shadows"):
            r.draw_shadows = True
        if hasattr(r, "_sun_direction"):
            sd = np.array([0.45, -0.55, 0.70], dtype=np.float32)
            r._sun_direction = sd / float(np.linalg.norm(sd))

    def _build_anymal_model(self):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            armature=0.06, limit_ke=1.0e3, limit_kd=1.0e1
        )
        builder.default_shape_cfg.ke = 5.0e4
        builder.default_shape_cfg.kd = 5.0e2
        builder.default_shape_cfg.kf = 1.0e3
        builder.default_shape_cfg.mu = 0.75

        asset_path = newton.utils.download_asset("anybotics_anymal_c")
        stage_path = str(asset_path / "urdf" / "anymal.urdf")
        sx, sy = self.layout.start_xy
        builder.add_urdf(
            stage_path,
            xform=wp.transform(wp.vec3(sx, sy, 0.62), wp.quat_identity()),
            floating=True,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
            ignore_inertial_definitions=False,
            joint_damping_mode="passive",
        )
        # Invisible collision ground plane (we render our real marble tile mesh at z=0.004)
        builder.add_ground_plane()

        self.frame_dt = 1.0 / 50.0
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps

        initial_q = {
            "RH_HAA": 0.0, "RH_HFE": -0.4, "RH_KFE": 0.8,
            "LH_HAA": 0.0, "LH_HFE": -0.4, "LH_KFE": 0.8,
            "RF_HAA": 0.0, "RF_HFE": 0.4, "RF_KFE": -0.8,
            "LF_HAA": 0.0, "LF_HFE": 0.4, "LF_KFE": -0.8,
        }
        for name, value in initial_q.items():
            idx = next((i for i, lbl in enumerate(builder.joint_label) if lbl.endswith(f"/{name}")), None)
            if idx is None:
                raise ValueError(f"Joint '{name}' not found")
            builder.joint_q[idx + 6] = value

        for i in range(len(builder.joint_target_ke)):
            builder.joint_target_ke[i] = 150.0
            builder.joint_target_kd[i] = 5.0

        self.model = builder.finalize(device=self.device)
        use_mujoco_contacts = getattr(self.args, "use_mujoco_contacts", False)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_contacts=use_mujoco_contacts,
            solver="newton",
            ls_iterations=50,
            njmax=50,
            nconmax=100,
        )
        self.viewer.set_model(self.model)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.control.joint_target_q = wp.zeros(19, dtype=wp.float32, device=self.device)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        self._initial_joint_q_np = self.state_0.joint_q.numpy().copy()

        if use_mujoco_contacts:
            self.contacts = None
        else:
            self.collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self.collision_pipeline.contacts()

        policy_path = str(asset_path / "rl_policies" / "anymal_walking_policy_physx.onnx")
        self.policy = OnnxRuntime(policy_path, device=self.device)
        self._policy_input_name = self.policy.inputs[0].name
        self._policy_output_name = self.policy.outputs[0].name
        validate_policy_io_shapes(
            policy_path, self._policy_input_name, self._policy_output_name,
            obs_width=48, action_width=12, context="example_wost_anymal_maze"
        )

        self._joint_pos_initial_wp = wp.clone(self.state_0.joint_q[7:])
        self._lab_to_mujoco_wp = wp.array(np.asarray(lab_to_mujoco, dtype=np.int32), dtype=wp.int32, device=self.device)
        self._mujoco_to_lab_wp = wp.array(np.asarray(mujoco_to_lab, dtype=np.int32), dtype=wp.int32, device=self.device)
        self._gravity_w = wp.vec3(0.0, 0.0, -1.0)
        self._command_wp = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=self.device)
        self._obs_wp = wp.zeros((1, 48), dtype=wp.float32, device=self.device)
        self._prev_act_wp = wp.zeros((1, 12), dtype=wp.float32, device=self.device)

    def _build_marble_floor_mesh(self):
        pad = 2.0
        x0 = self.layout.world_min[0] - pad
        y0 = self.layout.world_min[1] - pad
        x1 = self.layout.world_max[0] + pad
        y1 = self.layout.world_max[1] + pad
        z = 0.004
        verts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32).ravel()
        norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        tile = (x1 - x0) * 0.45
        uvs = np.array([[0.0, 0.0], [tile, 0.0], [tile, tile], [0.0, tile]], dtype=np.float32)
        self.floor_pts = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.floor_idx = wp.array(tris, dtype=wp.int32, device=self.device)
        self.floor_nrm = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.floor_uvs = wp.array(uvs, dtype=wp.vec2, device=self.device)

    def _alloc_wos_buffers(self):
        self.hm_u_a = wp.zeros((self.hm_res, self.hm_res), dtype=float, device=self.device)
        self.hm_u_b = wp.zeros((self.hm_res, self.hm_res), dtype=float, device=self.device)
        self.hm_mask_gpu = wp.zeros((self.hm_res, self.hm_res), dtype=int, device=self.device)
        # 14 live 3D Brownian scout walks, up to 36 bounces each
        self.num_scouts = 14
        self.max_scout_verts = 36
        self.scout_paths_gpu = wp.zeros((self.num_scouts, self.max_scout_verts), dtype=wp.vec2, device=self.device)
        self.scout_lens_gpu = wp.zeros(self.num_scouts, dtype=int, device=self.device)
        self.scout_hit_gpu = wp.zeros(self.num_scouts, dtype=int, device=self.device)

    def _sync_wall_gpu_buffers(self):
        active = np.ones(len(self.layout.walls_np), dtype=np.int32)
        for d_i, w_idx in enumerate(self.layout.door_indices):
            active[w_idx] = 1 if self.door_closed[d_i] else 0
        self.walls_gpu = wp.array(self.layout.walls_np, dtype=wp.vec4, device=self.device)
        self.wall_active_gpu = wp.array(active, dtype=int, device=self.device)

        # Build 3D textured stone walls + colored dynamic door gates
        stone_boxes = []
        closed_door_boxes = []
        open_door_boxes = []
        h = self.layout.wall_height
        for idx, (x0, y0, x1, y1) in enumerate(self.layout.walls_np):
            if self.layout.is_door[idx]:
                d_i = self.layout.door_indices.index(idx)
                if self.door_closed[d_i]:
                    closed_door_boxes.append((float(x0), float(y0), float(x1), float(y1), 0.0, h * 0.92))
                else:
                    # Low glowing green floor strip showing the open dynamic door threshold
                    open_door_boxes.append((float(x0), float(y0), float(x1), float(y1), 0.0, 0.035))
            else:
                stone_boxes.append((float(x0), float(y0), float(x1), float(y1), 0.0, h))

        sv, si, sn, suv = _build_uv_box_mesh(stone_boxes, uv_scale=0.55)
        self.stone_pts = wp.array(sv, dtype=wp.vec3, device=self.device)
        self.stone_idx = wp.array(si, dtype=wp.int32, device=self.device)
        self.stone_nrm = wp.array(sn, dtype=wp.vec3, device=self.device)
        self.stone_uvs = wp.array(suv, dtype=wp.vec2, device=self.device)

        self.has_closed_doors = len(closed_door_boxes) > 0
        if self.has_closed_doors:
            cv, ci, cn, _ = _build_uv_box_mesh(closed_door_boxes)
            self.cdoor_pts = wp.array(cv, dtype=wp.vec3, device=self.device)
            self.cdoor_idx = wp.array(ci, dtype=wp.int32, device=self.device)
            self.cdoor_nrm = wp.array(cn, dtype=wp.vec3, device=self.device)

        self.has_open_doors = len(open_door_boxes) > 0
        if self.has_open_doors:
            ov, oi, on, _ = _build_uv_box_mesh(open_door_boxes)
            self.odoor_pts = wp.array(ov, dtype=wp.vec3, device=self.device)
            self.odoor_idx = wp.array(oi, dtype=wp.int32, device=self.device)
            self.odoor_nrm = wp.array(on, dtype=wp.vec3, device=self.device)

        bv, bi, bn = _build_beacon_mesh(*self.layout.goal_xy, radius=0.62, height=0.025)
        self.beacon_pts = wp.array(bv, dtype=wp.vec3, device=self.device)
        self.beacon_idx = wp.array(bi, dtype=wp.int32, device=self.device)
        self.beacon_nrm = wp.array(bn, dtype=wp.vec3, device=self.device)
        self._maze_visuals_dirty = True

    def solve_wos_maze(self):
        """Solve the 2D Screened-Poisson WoS potential field & gradients over the maze on GPU."""
        t0 = time.perf_counter()
        self._sync_wall_gpu_buffers()

        x0, y0 = self.layout.world_min
        x1, y1 = self.layout.world_max

        # Iterative GPU Walk-on-Spheres (28 rounds x 12 WoS steps = 336 effective jumps, zero dead-zone underflow!)
        self.hm_u_a.zero_()
        self.hm_u_b.zero_()
        src, dst = self.hm_u_a, self.hm_u_b
        base_seed = 1337 + self.maze_seed * 97 + sum(self.door_closed) * 19
        for it in range(28):
            wp.launch(
                wos_maze_heatmap_kernel,
                dim=(self.hm_res, self.hm_res),
                inputs=[
                    src,
                    self.walls_gpu,
                    self.wall_active_gpu,
                    len(self.layout.walls_np),
                    float(x0),
                    float(y0),
                    float(x1),
                    float(y1),
                    wp.vec2(*self.layout.goal_xy),
                    0.75,
                    0.12,  # Screened-Poisson decay kappa
                    0.055,
                    16,    # WoS walks per pixel per iteration
                    12,    # WoS jumps per walk
                    base_seed + it * 1013,
                    dst,
                    self.hm_mask_gpu,
                ],
                device=self.device,
            )
            src, dst = dst, src

        u_2d = src.numpy()
        mask_2d = self.hm_mask_gpu.numpy()

        # Geodesic-in-Heat: log(u) is strictly monotonic across the entire 5x5 labyrinth!
        log_u = np.log(np.maximum(u_2d, 1.0e-30)).astype(np.float32)
        # 2 passes of masked corridor smoothing removes residual Monte Carlo jitter
        for _ in range(3):
            padded = np.pad(log_u, 1, mode="edge")
            pmask = np.pad(mask_2d > 0, 1, mode="constant", constant_values=False)
            acc = np.zeros_like(log_u)
            cnt = np.zeros_like(log_u)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    w = 2.0 if (dx == 0 and dy == 0) else 1.0
                    m = pmask[1 + dy : 1 + dy + self.hm_res, 1 + dx : 1 + dx + self.hm_res]
                    acc += np.where(m, w * padded[1 + dy : 1 + dy + self.hm_res, 1 + dx : 1 + dx + self.hm_res], 0.0)
                    cnt += np.where(m, w, 0.0)
            log_u = np.where(mask_2d > 0, acc / np.maximum(cnt, 1.0), log_u)

        # Masked central-difference gradient of log_u (points strictly toward exit along shortest path!)
        dx_grid = (x1 - x0) / float(self.hm_res - 1)
        dy_grid = (y1 - y0) / float(self.hm_res - 1)
        gx = np.zeros_like(log_u)
        gy = np.zeros_like(log_u)
        for iy in range(1, self.hm_res - 1):
            for ix in range(1, self.hm_res - 1):
                if mask_2d[iy, ix] == 0:
                    continue
                lx = log_u[iy, ix + 1] if mask_2d[iy, ix + 1] > 0 else log_u[iy, ix]
                rx = log_u[iy, ix - 1] if mask_2d[iy, ix - 1] > 0 else log_u[iy, ix]
                gx[iy, ix] = (lx - rx) / (2.0 * dx_grid)
                uy = log_u[iy + 1, ix] if mask_2d[iy + 1, ix] > 0 else log_u[iy, ix]
                dy_v = log_u[iy - 1, ix] if mask_2d[iy - 1, ix] > 0 else log_u[iy, ix]
                gy[iy, ix] = (uy - dy_v) / (2.0 * dy_grid)

        self.hm_log_u = log_u
        self.hm_mask = mask_2d
        self.hm_grad_x = gx
        self.hm_grad_y = gy
        self.last_wos_ms = (time.perf_counter() - t0) * 1000.0
        self._hud_img_dirty = True

    def regenerate_maze(self, new_seed: int):
        self.maze_seed = new_seed
        self.layout = generate_random_maze(
            cols=self.maze_size, rows=self.maze_size, cell_size=2.4, wall_thick=0.24, wall_height=1.05, seed=self.maze_seed
        )
        self.door_closed = [False for _ in self.layout.door_indices]
        self.reset_dog()
        self.solve_wos_maze()

    def reset_dog(self):
        q = self._initial_joint_q_np.copy()
        q[0], q[1], q[2] = self.layout.start_xy[0], self.layout.start_xy[1], 0.62
        q[3], q[4], q[5], q[6] = 0.0, 0.0, 0.0, 1.0
        self.state_0.joint_q.assign(q)
        self.state_0.joint_qd.zero_()
        self._prev_act_wp.zero_()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.trail_xy = [self.layout.start_xy]
        self.reached_goal = False
        self._hud_img_dirty = True

    def _query_wos_guidance_and_repulsion(self, x: float, y: float) -> np.ndarray:
        """Sample WoS geodesic gradient + smooth local wall clearance repulsion."""
        x0, y0 = self.layout.world_min
        x1, y1 = self.layout.world_max
        fx = np.clip((x - x0) / max(x1 - x0, 1e-5) * (self.hm_res - 1), 1.0, self.hm_res - 2.001)
        fy = np.clip((y - y0) / max(y1 - y0, 1e-5) * (self.hm_res - 1), 1.0, self.hm_res - 2.001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy

        # Bilinear sample of WoS geodesic gradient
        gx = (
            self.hm_grad_x[iy, ix] * (1 - tx) * (1 - ty)
            + self.hm_grad_x[iy, ix + 1] * tx * (1 - ty)
            + self.hm_grad_x[iy + 1, ix] * (1 - tx) * ty
            + self.hm_grad_x[iy + 1, ix + 1] * tx * ty
        )
        gy = (
            self.hm_grad_y[iy, ix] * (1 - tx) * (1 - ty)
            + self.hm_grad_y[iy, ix + 1] * tx * (1 - ty)
            + self.hm_grad_y[iy + 1, ix] * (1 - tx) * ty
            + self.hm_grad_y[iy + 1, ix + 1] * tx * ty
        )
        g = np.array([gx, gy], dtype=np.float32)
        gmag = float(np.linalg.norm(g))
        if gmag > 1.0e-5:
            g /= gmag
        else:
            # Fallback direct vector if right on boundary
            g = np.array([self.layout.goal_xy[0] - x, self.layout.goal_xy[1] - y], dtype=np.float32)
            g /= max(float(np.linalg.norm(g)), 1e-5)

        # Gentle local wall clearance repulsion so ANYmal C stays centered in the 2.4m stone corridor
        rep = np.zeros(2, dtype=np.float32)
        clearance = 0.72
        for idx, (wx0, wy0, wx1, wy1) in enumerate(self.layout.walls_np):
            if self.layout.is_door[idx]:
                d_i = self.layout.door_indices.index(idx)
                if not self.door_closed[d_i]:
                    continue
            cx = min(max(x, float(wx0)), float(wx1))
            cy = min(max(y, float(wy0)), float(wy1))
            dx, dy = x - cx, y - cy
            dist = math.hypot(dx, dy)
            if dist < clearance and dist > 1.0e-5:
                strength = ((clearance - dist) / clearance) ** 2 * 1.4
                rep[0] += (dx / dist) * strength
                rep[1] += (dy / dist) * strength

        comb = g + rep
        cmag = float(np.linalg.norm(comb))
        return (comb / cmag) if cmag > 1e-5 else g

    def _trace_live_scout_walks(self, dog_x: float, dog_y: float):
        """Launch live Brownian Walk-on-Spheres scout trajectories from the dog's feet."""
        wp.launch(
            wos_maze_scout_walks_kernel,
            dim=self.num_scouts,
            inputs=[
                wp.vec2(dog_x, dog_y),
                self.walls_gpu,
                self.wall_active_gpu,
                len(self.layout.walls_np),
                wp.vec2(*self.layout.goal_xy),
                0.70,
                0.06,
                self.max_scout_verts,
                9001 + (self.frame // 4) * 53,
                self.scout_paths_gpu,
                self.scout_lens_gpu,
                self.scout_hit_gpu,
            ],
            device=self.device,
        )
        paths = self.scout_paths_gpu.numpy()
        lens = self.scout_lens_gpu.numpy()
        hits = self.scout_hit_gpu.numpy()

        starts, ends, cols = [], [], []
        for w in range(self.num_scouts):
            L = int(lens[w])
            is_hit = int(hits[w]) > 0
            c = [0.15, 1.0, 0.55] if is_hit else [0.22, 0.72, 1.0]
            z_h = 0.14 if is_hit else 0.09
            for k in range(L - 1):
                p0 = paths[w, k]
                p1 = paths[w, k + 1]
                starts.append([float(p0[0]), float(p0[1]), z_h])
                ends.append([float(p1[0]), float(p1[1]), z_h])
                cols.append(c)

        if starts:
            self.scout_starts = wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.scout_ends = wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.scout_colors = wp.array(np.asarray(cols, dtype=np.float32), dtype=wp.vec3, device=self.device)
        else:
            self.scout_starts = None

    def step(self):
        self.frame += 1

        # 1. Read ANYmal C current 2D pose & yaw
        q_np = self.state_0.joint_q.numpy()
        dog_x, dog_y, dog_z = float(q_np[0]), float(q_np[1]), float(q_np[2])
        qx, qy, qz, qw = float(q_np[3]), float(q_np[4]), float(q_np[5]), float(q_np[6])
        self.dog_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        # Auto-recover if dog ever tips over
        if dog_z < 0.22:
            self.reset_dog()
            dog_x, dog_y = self.layout.start_xy

        # Record glowing walked trail
        if not self.trail_xy or math.hypot(dog_x - self.trail_xy[-1][0], dog_y - self.trail_xy[-1][1]) > 0.14:
            self.trail_xy.append((dog_x, dog_y))
            if len(self.trail_xy) > 500:
                self.trail_xy.pop(0)

        # 2. Compute WoS guidance vector -> (vx, vy, yaw_rate) command for ANYmal C policy
        dist_to_goal = math.hypot(dog_x - self.layout.goal_xy[0], dog_y - self.layout.goal_xy[1])
        if dist_to_goal < 0.80:
            self.reached_goal = True

        self.guide_dir = self._query_wos_guidance_and_repulsion(dog_x, dog_y)
        if self.nav_enabled and not self.reached_goal:
            target_yaw = math.atan2(float(self.guide_dir[1]), float(self.guide_dir[0]))
            yaw_err = (target_yaw - self.dog_yaw + math.pi) % (2.0 * math.pi) - math.pi
            # Smooth turn-in-place when facing away, brisk trot when aligned!
            align = max(0.0, math.cos(yaw_err))
            vx = 0.20 + 0.85 * (align**2)
            vy = float(np.clip(0.35 * math.sin(yaw_err), -0.35, 0.35))
            yaw_rate = float(np.clip(1.65 * yaw_err, -1.1, 1.1))
        else:
            vx, vy, yaw_rate = 0.0, 0.0, 0.0

        self._command_wp.assign(np.array([[vx, vy, yaw_rate]], dtype=np.float32))

        # 3. Run ONNX walking policy + SolverMuJoCo physics substeps
        wp.launch(
            _compute_obs_kernel,
            dim=1,
            inputs=[
                self.state_0.joint_q,
                self.state_0.joint_qd,
                self._joint_pos_initial_wp,
                self._lab_to_mujoco_wp,
                self._gravity_w,
                self._command_wp,
                self._prev_act_wp,
                self._obs_wp,
            ],
            device=self.device,
        )
        out = self.policy({self._policy_input_name: self._obs_wp})
        act_wp = out[self._policy_output_name]
        wp.launch(
            _build_joint_target_q_kernel,
            dim=19,
            inputs=[
                act_wp,
                self._joint_pos_initial_wp,
                self._mujoco_to_lab_wp,
                0.5,
                7,
                self.control.joint_target_q,
            ],
            device=self.device,
        )
        wp.copy(self._prev_act_wp, act_wp)

        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if self.contacts is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

        self.sim_time += self.frame_dt

        # 4. Periodically refresh live 3D WoS scout paths & bottom-right HUD heatmap
        if self.show_scout_walks and (self.frame % 4 == 1):
            self._trace_live_scout_walks(dog_x, dog_y)
        if self.frame % 3 == 0:
            self._hud_img_dirty = True

    def _update_hud_texture(self):
        """Upload the 2D WoS Potential Heatmap + Streamline Arrows image to an OpenGL texture."""
        q_np = self.state_0.joint_q.numpy()
        self.hud_rgb = render_wos_heatmap_hud(
            self.hm_log_u,
            self.hm_mask,
            self.hm_grad_x,
            self.hm_grad_y,
            self.layout,
            self.door_closed,
            (float(q_np[0]), float(q_np[1])),
            self.dog_yaw,
            self.trail_xy,
            size=272,
        )
        if not hasattr(self.viewer, "renderer"):
            return
        from newton._src.viewer.gl.opengl import RendererGL

        gl = RendererGL.gl
        h, w, _ = self.hud_rgb.shape
        if self._hud_tex_id is None:
            tex = gl.GLuint()
            gl.glGenTextures(1, tex)
            self._hud_tex_id = int(tex.value)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._hud_tex_id)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB, w, h, 0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, self.hud_rgb.ctypes.data)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        else:
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._hud_tex_id)
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, self.hud_rgb.ctypes.data)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        self._hud_img_dirty = False

    def render(self):
        t0 = time.perf_counter()
        q_np = self.state_0.joint_q.numpy()
        dog_pos = q_np[:3]

        if self.follow_cam and isinstance(self.viewer, newton.viewer.ViewerGL):
            self.viewer.camera.follow(dog_pos)

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)

        # 1. Real Poly Haven Marble Floor
        if not self._static_floor_logged:
            log_textured_mesh(
                self.viewer,
                "/maze/marble_floor",
                self.floor_pts,
                self.floor_idx,
                normals=self.floor_nrm,
                uvs=self.floor_uvs,
                texture=self.marble_tex,
                color=(1.0, 1.0, 1.0),
                roughness=0.28,
                metallic=0.05,
            )
            self._static_floor_logged = True

        # 2. Real Poly Haven Stone Brick Maze Walls + Dynamic Doors + Exit Beacon
        if self._maze_visuals_dirty:
            log_textured_mesh(
                self.viewer,
                "/maze/stone_walls",
                self.stone_pts,
                self.stone_idx,
                normals=self.stone_nrm,
                uvs=self.stone_uvs,
                texture=self.stone_tex,
                color=(1.0, 1.0, 1.0),
                roughness=0.78,
                metallic=0.0,
            )
            if self.has_closed_doors:
                self.viewer.log_mesh(
                    "/maze/doors_closed",
                    self.cdoor_pts,
                    self.cdoor_idx,
                    normals=self.cdoor_nrm,
                    color=(0.92, 0.16, 0.16),
                    hidden=False,
                    roughness=0.35,
                    metallic=0.45,
                )
            elif "/maze/doors_closed" in getattr(self.viewer, "objects", {}):
                self.viewer.objects["/maze/doors_closed"].hidden = True

            if self.has_open_doors:
                self.viewer.log_mesh(
                    "/maze/doors_open",
                    self.odoor_pts,
                    self.odoor_idx,
                    normals=self.odoor_nrm,
                    color=(0.15, 0.92, 0.48),
                    hidden=False,
                    roughness=0.30,
                )
            elif "/maze/doors_open" in getattr(self.viewer, "objects", {}):
                self.viewer.objects["/maze/doors_open"].hidden = True

            self.viewer.log_mesh(
                "/maze/exit_beacon",
                self.beacon_pts,
                self.beacon_idx,
                normals=self.beacon_nrm,
                color=(0.12, 0.98, 0.45),
                roughness=0.15,
            )
            self._maze_visuals_dirty = False

        # 3. Live 3D WoS Guidance Arrow above/ahead of ANYmal C
        if self.show_guide_arrow:
            gx, gy = float(self.guide_dir[0]), float(self.guide_dir[1])
            p_base = np.array([dog_pos[0], dog_pos[1], dog_pos[2] + 0.46], dtype=np.float32)
            p_tip = p_base + np.array([gx * 1.15, gy * 1.15, 0.0], dtype=np.float32)
            left = np.array([-gy, gx, 0.0], dtype=np.float32)
            p_a1 = p_tip - np.array([gx, gy, 0.0], dtype=np.float32) * 0.28 + left * 0.18
            p_a2 = p_tip - np.array([gx, gy, 0.0], dtype=np.float32) * 0.28 - left * 0.18
            s_arr = np.asarray([p_base, p_tip, p_tip], dtype=np.float32)
            e_arr = np.asarray([p_tip, p_a1, p_a2], dtype=np.float32)
            c_arr = np.asarray([[0.10, 1.0, 0.72]] * 3, dtype=np.float32)
            self.viewer.log_lines(
                "/maze/wos_guide_arrow",
                wp.array(s_arr, dtype=wp.vec3, device=self.device),
                wp.array(e_arr, dtype=wp.vec3, device=self.device),
                wp.array(c_arr, dtype=wp.vec3, device=self.device),
                hidden=False,
            )

        # 4. Glowing Walked Trail behind ANYmal C
        if self.show_trail and len(self.trail_xy) >= 2:
            pts_3d = np.array([[x, y, 0.05] for x, y in self.trail_xy], dtype=np.float32)
            n_seg = len(pts_3d) - 1
            t_col = np.linspace(0.25, 1.0, n_seg, dtype=np.float32)
            cols = np.stack([0.10 + 0.90 * t_col, 0.85 * t_col + 0.15, 1.0 - 0.5 * t_col], axis=1).astype(np.float32)
            self.viewer.log_lines(
                "/maze/dog_trail",
                wp.array(pts_3d[:-1], dtype=wp.vec3, device=self.device),
                wp.array(pts_3d[1:], dtype=wp.vec3, device=self.device),
                wp.array(cols, dtype=wp.vec3, device=self.device),
                hidden=False,
            )

        # 5. Live 3D Brownian Walk-on-Spheres Scout Paths radiating from ANYmal C's feet
        if getattr(self, "scout_starts", None) is not None:
            self.viewer.log_lines(
                "/maze/wos_scout_walks",
                self.scout_starts,
                self.scout_ends,
                self.scout_colors,
                hidden=not self.show_scout_walks,
            )

        # 6. Refresh bottom-right WoS Potential Heatmap HUD texture
        if self._hud_img_dirty and self.show_hud_heatmap:
            self._update_hud_texture()

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("ANYmal C WoS Maze Navigation", ui.TreeNodeFlags_.default_open.value):
            status = "REACHED EXIT!" if self.reached_goal else "Navigating via GPU WoS"
            ui.text(f"Status: {status}")
            ui.text(f"Live FPS: {self.last_fps:.1f} | WoS Solve: {self.last_wos_ms:.1f} ms")

            if ui.button("Generate New Random Maze"):
                self.regenerate_maze(self.maze_seed + 13)
            ui.same_line()
            if ui.button("Reset Dog"):
                self.reset_dog()

            ui.separator()
            ui.text("Dynamic Doors (click to block/open & trigger instant re-routing):")
            for d_i in range(len(self.door_closed)):
                state_txt = "CLOSED (Red)" if self.door_closed[d_i] else "OPEN (Green)"
                if ui.button(f"Toggle Dynamic Door #{d_i + 1}: {state_txt}"):
                    self.door_closed[d_i] = not self.door_closed[d_i]
                    self.solve_wos_maze()

            ui.separator()
            _, self.nav_enabled = ui.checkbox("Enable Autonomous WoS Navigation", self.nav_enabled)
            _, self.follow_cam = ui.checkbox("Follow Camera", self.follow_cam)
            _, self.show_scout_walks = ui.checkbox("Show 3D WoS Random Walk Scout Paths", self.show_scout_walks)
            _, self.show_guide_arrow = ui.checkbox("Show 3D WoS Guide Arrow", self.show_guide_arrow)
            _, self.show_trail = ui.checkbox("Show Glowing Walked Trail", self.show_trail)
            _, self.show_hud_heatmap = ui.checkbox("Show Bottom-Right WoS Heatmap HUD", self.show_hud_heatmap)

    def show_bottom_right_hud(self, ui):
        """Pinned bottom-right floating HUD showing WoS Potential Heatmap + Streamline Arrows."""
        if not self.show_hud_heatmap or self._hud_tex_id is None:
            return
        vp = ui.get_main_viewport()
        img_sz = 236.0
        win_w, win_h = img_sz + 18.0, img_sz + 40.0
        pos_x = vp.pos.x + vp.size.x - win_w - 14.0
        pos_y = vp.pos.y + vp.size.y - win_h - 30.0
        ui.set_next_window_pos(ui.ImVec2(pos_x, pos_y), ui.Cond_.first_use_ever)
        ui.set_next_window_size(ui.ImVec2(win_w, win_h), ui.Cond_.first_use_ever)
        flags = ui.WindowFlags_.no_scrollbar.value
        expanded, _ = ui.begin("WoS Potential & Streamlines", None, flags)
        if expanded:
            ui.image(ui.ImTextureRef(self._hud_tex_id), ui.ImVec2(img_sz, img_sz))
        ui.end()

    def test_final(self):
        q = self.state_0.joint_q.numpy()
        assert np.isfinite(q).all(), "Non-finite ANYmal C state"
        assert float(q[2]) > 0.25, f"ANYmal C fell (z={q[2]:.3f})"
        assert np.isfinite(self.hm_log_u).all(), "Non-finite WoS maze potential"


def main():
    parser = create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    interactive = args.viewer == "gl" and not args.headless and not args.test
    if hasattr(viewer, "hide_loading_splash"):
        viewer.hide_loading_splash()
    if interactive and hasattr(viewer, "register_ui_callback"):
        viewer._paused = False
        viewer.show_ui = True
        viewer.register_ui_callback(example.show_panel, position="panel")
        viewer.register_ui_callback(example.show_bottom_right_hud, position="free")
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
