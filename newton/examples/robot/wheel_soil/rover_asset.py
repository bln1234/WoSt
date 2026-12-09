# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Read the uncompressed GLB rover without adding importer dependencies."""

import json
import struct
from pathlib import Path

import numpy as np

WHEEL_NAMES = ("wheel-front-right", "wheel-front-left", "wheel-rear-right", "wheel-rear-left")


def load_rover(path: Path):
    """Return colored mesh parts and wheel geometry in X-forward, Z-up metres.

    Supports embedded GLB triangle primitives, node TRS/matrices and indexed
    or unindexed meshes. This asset uses flat material colors, not textures.
    """
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        raise ValueError(f"Expected a glTF 2.0 binary model: {path}")
    offset, document, binary = 12, None, None
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + size]
        if kind == 0x4E4F534A:
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += size + 8
    if document is None or binary is None:
        raise ValueError("GLB must contain JSON and embedded binary geometry")
    if set(document.get("extensionsRequired", [])) - {"KHR_mesh_quantization"}:
        raise ValueError("Compressed/extension GLB is unsupported; export an uncompressed GLB")

    def accessor(index):
        a = document["accessors"][index]
        if "sparse" in a:
            raise ValueError("Sparse GLB accessors are unsupported")
        view = document["bufferViews"][a["bufferView"]]
        if view.get("buffer", 0) != 0:
            raise ValueError("Only the embedded GLB buffer is supported")
        dtype = np.dtype(
            {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        )
        columns = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", columns * dtype.itemsize)
        values = np.ndarray(
            (a["count"], columns), dtype=dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize)
        ).copy()
        if a.get("normalized", False) and dtype.kind in "iu":
            values = values.astype(np.float32) / np.iinfo(dtype).max
            if dtype.kind == "i":
                values = np.maximum(values, -1.0)
        return values

    parts = []
    # Right-handed glTF (+Z forward, +Y up) to Newton (+X forward, +Z up).
    basis = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], dtype=float)

    def visit(index, parent):
        node = document["nodes"][index]
        transform = np.eye(4)
        if "matrix" in node:
            transform = np.array(node["matrix"]).reshape(4, 4).T
        else:
            x, y, z, w = node.get("rotation", [0, 0, 0, 1])
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            transform[:3, :3] = rotation @ np.diag(node.get("scale", [1, 1, 1]))
            transform[:3, 3] = node.get("translation", [0, 0, 0])
        transform = parent @ transform
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    raise ValueError("Rover GLB must use triangle primitives")
                points = accessor(primitive["attributes"]["POSITION"])
                points = (points @ transform[:3, :3].T + transform[:3, 3]) @ basis.T
                indices = accessor(primitive["indices"]).ravel() if "indices" in primitive else np.arange(len(points))
                if len(indices) % 3 or np.max(indices) >= len(points):
                    raise ValueError("Invalid triangle indices in rover GLB")
                material = document.get("materials", [{}])[primitive.get("material", 0)]
                color = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.7, 0.7, 0.7, 1])[:3]
                parts.append(
                    (node.get("name", "part"), points.astype(np.float32), indices.astype(np.int32), tuple(color))
                )
        for child in node.get("children", []):
            visit(child, transform)

    for index in document["scenes"][document.get("scene", 0)]["nodes"]:
        visit(index, np.eye(4))
    wheels = []
    for name in WHEEL_NAMES:
        meshes = [p[1] for p in parts if p[0] == name]
        if not meshes:
            raise ValueError(f"Missing GLB wheel node: {name}")
        points = np.concatenate(meshes)
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) * 0.5
        radius = max(high[0] - low[0], high[2] - low[2]) * 0.5
        width = high[1] - low[1]
        wheels.append((center, float(radius), float(width)))
    return parts, wheels
