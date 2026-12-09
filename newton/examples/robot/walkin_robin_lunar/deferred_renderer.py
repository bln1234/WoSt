# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Stage 6: Deferred Shading G-Buffer renderer, progressive accumulation & Figure-1 style visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont


# Inferno-like colormap control points for Kelvin thermal visualization
_INFERNO_STOPS = np.array(
    [
        [0.00, 0.001, 0.000, 0.014],
        [0.15, 0.145, 0.047, 0.320],
        [0.33, 0.420, 0.095, 0.431],
        [0.50, 0.716, 0.215, 0.330],
        [0.67, 0.929, 0.412, 0.145],
        [0.84, 0.988, 0.680, 0.075],
        [1.00, 0.988, 0.998, 0.645],
    ],
    dtype=np.float32,
)


def apply_colormap(
    values: np.ndarray,
    vmin: float,
    vmax: float,
    bg_rgb=(12, 12, 18),
    normals: np.ndarray | None = None,
    light_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Map 2D scalar field (NaN = background) to RGB uint8 image with optional subtle 3D normal relief."""
    h, w = values.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = bg_rgb
    valid = np.isfinite(values)
    if not np.any(valid):
        return out
    t = np.clip((values[valid] - vmin) / max(vmax - vmin, 1.0e-6), 0.0, 1.0)
    r = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 1])
    g = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 2])
    b = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 3])

    if normals is not None:
        n_valid = normals.reshape(h, w, 3)[valid]
        key_dir = (
            np.asarray(light_dir, dtype=np.float32)
            if light_dir is not None
            else np.array([-0.45, -0.55, 0.70], dtype=np.float32)
        )
        key_dir = key_dir / max(float(np.linalg.norm(key_dir)), 1.0e-8)
        fill_dir = np.array([-0.55, -0.60, 0.58], dtype=np.float32)
        lambert = np.clip(n_valid @ key_dir, 0.0, 1.0)
        rim = np.abs(n_valid @ fill_dir)
        relief = 0.86 + 0.18 * (0.55 * lambert + 0.45 * rim)
        r = r * relief
        g = g * relief
        b = b * relief

    out[valid, 0] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
    out[valid, 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    out[valid, 2] = np.clip(b * 255.0, 0, 255).astype(np.uint8)
    return out


_COLORBAR_FOOTER_CACHE: dict[tuple, np.ndarray] = {}


def append_temperature_colorbar(
    rgb: np.ndarray,
    t_min: float,
    t_max: float,
    min_width: int = 360,
    n_ticks: int = 5,
    bg_rgb: tuple[int, int, int] = (14, 14, 20),
) -> np.ndarray:
    """Append a crisp horizontal temperature colorbar + Kelvin tick labels beneath a thermal RGB image."""
    h0, w0, _ = rgb.shape
    if w0 >= min_width:
        w, h = w0, h0
        top_arr = rgb
    else:
        scale = float(min_width) / float(w0)
        w = int(round(w0 * scale))
        h = int(round(h0 * scale))
        top_arr = np.asarray(Image.fromarray(rgb).resize((w, h), Image.NEAREST), dtype=np.uint8)

    cache_key = (w, h, round(float(t_min), 2), round(float(t_max), 2), int(n_ticks), bg_rgb)
    footer_arr = _COLORBAR_FOOTER_CACHE.get(cache_key)
    if footer_arr is None:
        bar_h = max(14, int(round(h * 0.06)))
        pad_top = 8
        pad_x = 18
        text_h = 20
        footer_h = pad_top + bar_h + text_h + 6

        footer = Image.new("RGB", (w, footer_h), bg_rgb)
        bar_w = max(w - 2 * pad_x, 16)
        t_grad = np.linspace(0.0, 1.0, bar_w, dtype=np.float32)
        r = np.clip(np.interp(t_grad, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 1]) * 255.0, 0, 255).astype(np.uint8)
        g = np.clip(np.interp(t_grad, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 2]) * 255.0, 0, 255).astype(np.uint8)
        b = np.clip(np.interp(t_grad, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 3]) * 255.0, 0, 255).astype(np.uint8)
        bar_strip = np.stack([r, g, b], axis=1)[None, :, :]
        bar_arr = np.repeat(bar_strip, bar_h, axis=0)
        footer.paste(Image.fromarray(bar_arr), (pad_x, pad_top))

        draw = ImageDraw.Draw(footer)
        draw.rectangle([pad_x, pad_top, pad_x + bar_w - 1, pad_top + bar_h - 1], outline=(160, 160, 175), width=1)

        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except OSError:
            font = ImageFont.load_default()

        for i in range(n_ticks):
            frac = float(i) / float(max(n_ticks - 1, 1))
            tx = pad_x + int(round(frac * (bar_w - 1)))
            temp_val = t_min + frac * (t_max - t_min)
            label = f"{temp_val:.0f}K"
            draw.line([(tx, pad_top + bar_h), (tx, pad_top + bar_h + 3)], fill=(210, 210, 220), width=1)

            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            if i == 0:
                lx = pad_x
            elif i == n_ticks - 1:
                lx = pad_x + bar_w - tw
            else:
                lx = tx - tw // 2
            lx = max(2, min(w - tw - 2, lx))
            draw.text((lx, pad_top + bar_h + 4), label, fill=(235, 235, 245), font=font)

        footer_arr = np.asarray(footer, dtype=np.uint8)
        _COLORBAR_FOOTER_CACHE[cache_key] = footer_arr

    return np.concatenate([top_arr, footer_arr], axis=0)


@wp.kernel
def joint_bilateral_denoise_kernel(
    gbuf_pos: wp.array(dtype=wp.vec3),
    gbuf_normal: wp.array(dtype=wp.vec3),
    gbuf_face: wp.array(dtype=int),
    temp_sum: wp.array(dtype=float),
    sample_count: wp.array(dtype=int),
    width: int,
    height: int,
    radius: int,
    sigma_pos: float,
    out_temp: wp.array(dtype=float),
):
    """Edge-preserving joint bilateral filter + hole filling using G-buffer 3D position & normal."""
    tid = wp.tid()
    if tid >= width * height:
        return

    if gbuf_face[tid] < 0:
        out_temp[tid] = -1.0
        return

    py = tid // width
    px = tid - py * width
    p0 = gbuf_pos[tid]
    n0 = gbuf_normal[tid]
    c0 = sample_count[tid]

    # Adaptively shrink filter radius as per-pixel sample count converges
    eff_r = radius
    if c0 >= 32:
        eff_r = 1
    elif c0 >= 12:
        eff_r = wp.min(radius, 2)

    w_sum = float(0.0)
    t_sum = float(0.0)
    inv_2sig_s2 = 1.0 / (2.0 * float(eff_r * eff_r) + 1.0)
    inv_2sig_p2 = 1.0 / wp.max(2.0 * sigma_pos * sigma_pos, 1.0e-6)

    for dy in range(-eff_r, eff_r + 1):
        ny = py + dy
        if ny < 0 or ny >= height:
            continue
        for dx in range(-eff_r, eff_r + 1):
            nx = px + dx
            if nx < 0 or nx >= width:
                continue
            nid = ny * width + nx
            nc = sample_count[nid]
            if nc <= 0 or gbuf_face[nid] < 0:
                continue

            # Spatial weight
            w_s = wp.exp(-float(dx * dx + dy * dy) * inv_2sig_s2)
            # 3D position weight (stops bleeding across depth discontinuities)
            dp = gbuf_pos[nid] - p0
            w_p = wp.exp(-wp.dot(dp, dp) * inv_2sig_p2)
            # Normal weight (preserves sharp geometric creases & shadow edges)
            ndot = wp.max(0.0, wp.dot(gbuf_normal[nid], n0))
            w_n = ndot * ndot * ndot * ndot
            # Confidence weight proportional to neighbor sample count
            w = w_s * w_p * w_n * float(wp.min(nc, 16))

            t_val = temp_sum[nid] / float(nc)
            t_sum = t_sum + w * t_val
            w_sum = w_sum + w

    if w_sum > 1.0e-8:
        out_temp[tid] = t_sum / w_sum
    elif c0 > 0:
        out_temp[tid] = temp_sum[tid] / float(c0)
    else:
        out_temp[tid] = -1.0


@wp.kernel
def render_gbuffer_kernel(
    mesh_id: wp.uint64,
    reference_mesh_id: wp.uint64,
    eye: wp.vec3,
    cam_right: wp.vec3,
    cam_up: wp.vec3,
    cam_fwd: wp.vec3,
    tan_half_fov: float,
    aspect: float,
    width: int,
    height: int,
    out_pos: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_face: wp.array(dtype=int),
    reference_positions: wp.array[wp.vec3],
    reference_normals: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid >= width * height:
        return
    py = tid // width
    px = tid - py * width

    ndc_x = (2.0 * (float(px) + 0.5) / float(width) - 1.0) * aspect * tan_half_fov
    ndc_y = (1.0 - 2.0 * (float(py) + 0.5) / float(height)) * tan_half_fov
    ray_dir = wp.normalize(cam_fwd + cam_right * ndc_x + cam_up * ndc_y)

    q = wp.mesh_query_ray(mesh_id, eye, ray_dir, 1.0e4)
    if q.result:
        out_pos[tid] = eye + ray_dir * q.t
        out_normal[tid] = wp.normalize(q.normal)
        out_face[tid] = q.face
        # The two meshes share topology. Trace visibility in the posed mesh and
        # evaluate the same material point in the thermal solver's coordinates.
        reference_positions[tid] = wp.mesh_eval_position(reference_mesh_id, q.face, q.u, q.v)
        reference_normals[tid] = wp.mesh_eval_face_normal(reference_mesh_id, q.face)
    else:
        out_pos[tid] = wp.vec3(0.0, 0.0, 0.0)
        out_normal[tid] = wp.vec3(0.0, 0.0, 0.0)
        out_face[tid] = -1
        reference_positions[tid] = wp.vec3(0.0)
        reference_normals[tid] = wp.vec3(0.0)


class DeferredThermalRenderer:
    """Deferred shading G-buffer + progressive Monte Carlo accumulation buffer."""

    def __init__(self, width: int = 160, height: int = 120, device: str | wp.Device = "cuda:0"):
        self.width = int(width)
        self.height = int(height)
        self.device = wp.get_device(device)
        self.n_pixels = self.width * self.height

        self._pos_gpu = wp.zeros(self.n_pixels, dtype=wp.vec3, device=self.device)
        self._nrm_gpu = wp.zeros(self.n_pixels, dtype=wp.vec3, device=self.device)
        self._face_gpu = wp.full(self.n_pixels, -1, dtype=int, device=self.device)
        self.reference_positions = wp.empty(self.n_pixels, dtype=wp.vec3, device=self.device)
        self.reference_normals = wp.empty(self.n_pixels, dtype=wp.vec3, device=self.device)

        # GPU-resident progressive accumulation buffers (zero host-device roundtrip per walk)
        self.temp_sum_gpu = wp.zeros(self.n_pixels, dtype=float, device=self.device)
        self.sample_count_gpu = wp.zeros(self.n_pixels, dtype=int, device=self.device)
        self._denoised_temp_gpu = wp.full(self.n_pixels, -1.0, dtype=float, device=self.device)

        self.positions = np.zeros((self.n_pixels, 3), dtype=np.float32)
        self.normals = np.zeros((self.n_pixels, 3), dtype=np.float32)
        self.face_ids = np.full(self.n_pixels, -1, dtype=np.int32)

        self.temp_sum = np.zeros(self.n_pixels, dtype=np.float64)
        self.sample_count = np.zeros(self.n_pixels, dtype=np.int32)
        self.last_camera_key: tuple | None = None
        self.reset_count = 0

    def reset_accumulation(self) -> None:
        self.temp_sum_gpu.zero_()
        self.sample_count_gpu.zero_()
        self.temp_sum.fill(0.0)
        self.sample_count.fill(0)
        self.reset_count += 1

    def sync_gpu_accumulation(self) -> None:
        """Download GPU accumulation buffers to host numpy arrays for display/statistics."""
        self.temp_sum = self.temp_sum_gpu.numpy().astype(np.float64)
        self.sample_count = self.sample_count_gpu.numpy()

    def capture_gbuffer(
        self,
        shadow_mesh: wp.Mesh,
        eye: np.ndarray,
        target: np.ndarray,
        up: tuple[float, float, float] = (0.0, 0.0, 1.0),
        fov_deg: float = 42.0,
        revision: int = 0,
        reference_mesh: wp.Mesh | None = None,
        quantize_camera: bool = True,
    ) -> bool:
        eye_v = np.asarray(eye, dtype=np.float32)
        tgt_v = np.asarray(target, dtype=np.float32)
        fwd = tgt_v - eye_v
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1.0e-8)
        up_v = np.asarray(up, dtype=np.float32)
        right = np.cross(fwd, up_v)
        r_len = float(np.linalg.norm(right))
        if r_len < 1.0e-6:
            right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            r_len = float(np.linalg.norm(right))
        right = right / max(r_len, 1.0e-8)
        cam_up = np.cross(right, fwd)

        if quantize_camera:
            # Anti-jitter threshold (2 cm position / 0.02 dir) for progressive MC accumulation
            cam_key = (
                tuple(np.round(eye_v / 0.02).astype(int).tolist()),
                tuple(np.round(fwd / 0.02).astype(int).tolist()),
                tuple(np.round(cam_up / 0.02).astype(int).tolist()),
                round(fov_deg, 1),
                revision,
            )
        else:
            cam_key = (
                tuple(np.round(eye_v / 1.0e-4).astype(int).tolist()),
                tuple(np.round(fwd / 1.0e-4).astype(int).tolist()),
                tuple(np.round(cam_up / 1.0e-4).astype(int).tolist()),
                round(fov_deg, 2),
                revision,
            )
        if cam_key == self.last_camera_key:
            return False

        self.last_camera_key = cam_key
        self.reset_accumulation()

        tan_half_fov = float(np.tan(np.deg2rad(fov_deg) * 0.5))
        aspect = float(self.width) / float(self.height)
        wp.launch(
            render_gbuffer_kernel,
            dim=self.n_pixels,
            inputs=[
                shadow_mesh.id,
                shadow_mesh.id if reference_mesh is None else reference_mesh.id,
                wp.vec3(*eye_v.tolist()),
                wp.vec3(*right.tolist()),
                wp.vec3(*cam_up.tolist()),
                wp.vec3(*fwd.tolist()),
                tan_half_fov,
                aspect,
                self.width,
                self.height,
            ],
            outputs=[self._pos_gpu, self._nrm_gpu, self._face_gpu, self.reference_positions, self.reference_normals],
            device=self.device,
        )
        self.positions = self._pos_gpu.numpy()
        self.normals = self._nrm_gpu.numpy()
        self.face_ids = self._face_gpu.numpy()
        return True

    def accumulate_batch(self, pixel_indices: np.ndarray, batch_mean: np.ndarray, n_samples: int) -> None:
        self.temp_sum[pixel_indices] += batch_mean.astype(np.float64) * float(n_samples)
        self.sample_count[pixel_indices] += int(n_samples)

    def get_temperature_image(self) -> np.ndarray:
        out = np.full(self.n_pixels, np.nan, dtype=np.float32)
        valid = self.sample_count > 0
        out[valid] = (self.temp_sum[valid] / self.sample_count[valid]).astype(np.float32)
        return out.reshape(self.height, self.width)

    def render_rgb_temperature(
        self,
        t_min: float = 150.0,
        t_max: float = 420.0,
        denoise: bool = True,
        filter_radius: int = 3,
        light_dir: np.ndarray | None = None,
    ) -> np.ndarray:
        nrm_2d = self.normals.reshape(self.height, self.width, 3)
        if denoise:
            wp.launch(
                joint_bilateral_denoise_kernel,
                dim=self.n_pixels,
                inputs=[
                    self._pos_gpu,
                    self._nrm_gpu,
                    self._face_gpu,
                    self.temp_sum_gpu,
                    self.sample_count_gpu,
                    self.width,
                    self.height,
                    int(filter_radius),
                    0.18,
                ],
                outputs=[self._denoised_temp_gpu],
                device=self.device,
            )
            wp.synchronize_device(self.device)
            t_arr = self._denoised_temp_gpu.numpy()
            t_arr = np.where(t_arr > 0.0, t_arr, np.nan).reshape(self.height, self.width)
            return apply_colormap(t_arr, t_min, t_max, normals=nrm_2d, light_dir=light_dir)
        return apply_colormap(self.get_temperature_image(), t_min, t_max, normals=nrm_2d, light_dir=light_dir)

    def render_decomposed_rgb(
        self,
        decomp_solver,
        t_min: float = 150.0,
        t_max: float = 420.0,
        light_dir: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shade high-res G-buffer deterministically with zero noise via DecomposedRobinSolver."""
        decomp_solver.shade_gbuffer_gpu(self.reference_positions, self._face_gpu, self._denoised_temp_gpu)
        wp.synchronize_device(self.device)
        t_arr = self._denoised_temp_gpu.numpy()
        temp_2d = np.where(t_arr > 0.0, t_arr, np.nan).reshape(self.height, self.width)
        nrm_2d = self.normals.reshape(self.height, self.width, 3)
        return apply_colormap(temp_2d, t_min, t_max, normals=nrm_2d, light_dir=light_dir), temp_2d

    def render_gbuffer_visualizations(
        self, tri_q_abs: np.ndarray, tri_mu: np.ndarray, sun_dir: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Generate Figure-1 style diagnostic buffers: shaded, position, radiant_flux, robin_mu."""
        h, w = self.height, self.width
        valid = self.face_ids >= 0
        faces = np.maximum(self.face_ids, 0)

        # 1. Lambertian shaded geometry preview
        shaded = np.full((self.n_pixels, 3), 24, dtype=np.uint8)
        if np.any(valid):
            ndotl = np.clip(self.normals[valid] @ sun_dir, 0.0, 1.0)
            lum = (0.22 + 0.78 * ndotl) * 235.0
            shaded[valid, 0] = np.clip(lum * 0.96, 0, 255).astype(np.uint8)
            shaded[valid, 1] = np.clip(lum * 0.92, 0, 255).astype(np.uint8)
            shaded[valid, 2] = np.clip(lum * 0.86, 0, 255).astype(np.uint8)

        # 2. World-space XYZ position buffer (normalized to [0, 255])
        pos_img = np.zeros((self.n_pixels, 3), dtype=np.uint8)
        if np.any(valid):
            p = self.positions[valid]
            pmin, pmax = p.min(axis=0), p.max(axis=0)
            pnorm = (p - pmin) / np.maximum(pmax - pmin, 1.0e-5)
            pos_img[valid] = np.clip(pnorm * 255.0, 0, 255).astype(np.uint8)

        # 3. Radiant flux density [W/m^2]
        flux_2d = np.full(self.n_pixels, np.nan, dtype=np.float32)
        flux_2d[valid] = tri_q_abs[faces[valid]]
        flux_img = apply_colormap(flux_2d.reshape(h, w), 0.0, max(float(np.nanmax(flux_2d)), 100.0))

        # 4. Robin coefficient mu
        mu_2d = np.full(self.n_pixels, np.nan, dtype=np.float32)
        mu_2d[valid] = tri_mu[faces[valid]]
        mu_img = apply_colormap(mu_2d.reshape(h, w), 0.0, max(float(np.nanmax(mu_2d)), 0.1))

        return {
            "shaded": shaded.reshape(h, w, 3),
            "position": pos_img.reshape(h, w, 3),
            "radiant_flux": flux_img,
            "robin_mu": mu_img,
        }


def save_figure1_board(
    out_path: str | Path,
    gbuf_imgs: dict[str, np.ndarray],
    preview_rgb: np.ndarray,
    solution_rgb: np.ndarray,
    closeups: list[tuple[np.ndarray, np.ndarray]],
) -> Path:
    """Assemble a Figure-1 style composite board (top: 6 G-buffer + progressive tiles; bottom: 3 closeups)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = solution_rgb.shape

    top_row1 = np.concatenate([gbuf_imgs["shaded"], gbuf_imgs["position"], gbuf_imgs["radiant_flux"]], axis=1)
    top_row2 = np.concatenate([gbuf_imgs["robin_mu"], preview_rgb, solution_rgb], axis=1)
    rows = [top_row1, top_row2]

    if closeups:
        # Place 3 pairs (shaded + thermal) side-by-side in the bottom row, resized to fit 3*w
        total_w = 3 * w
        n_tiles = len(closeups) * 2
        tile_w = total_w // n_tiles
        tile_h = int(tile_w * h / w)
        bot_tiles = []
        for sh, th in closeups:
            bot_tiles.append(np.asarray(Image.fromarray(sh).resize((tile_w, tile_h), Image.BILINEAR)))
            bot_tiles.append(np.asarray(Image.fromarray(th).resize((tile_w, tile_h), Image.BILINEAR)))
        bot_row = np.concatenate(bot_tiles, axis=1)
        if bot_row.shape[1] < total_w:
            pad = np.zeros((tile_h, total_w - bot_row.shape[1], 3), dtype=np.uint8)
            bot_row = np.concatenate([bot_row, pad], axis=1)
        rows.append(bot_row)

    board = np.concatenate(rows, axis=0)
    Image.fromarray(board).save(out_path)
    return out_path
