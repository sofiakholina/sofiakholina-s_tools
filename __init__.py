"""s_tools: own ComfyUI nodes and UI helpers.

- Save 3D: saves a MESH (or a textured TRIMESH from UltraTex) as FBX / OBJ / GLB to the ComfyUI output folder
  or any folder; a texture is written as PNG next to OBJ / FBX and embedded in GLB.
- UltraTex glue nodes (ultratex.py).
- Load Image (optional): image upload that may stay empty; outputs the image and a "use" flag.
- "Clear" button on s_tools nodes with a standard image upload widget (js/s_tools.js); other nodes are not touched.

Uses only the classic node API (NODE_CLASS_MAPPINGS) and numpy, no imports of ComfyUI internals,
so the pack keeps loading across ComfyUI updates.
"""

import asyncio
import copy
import hashlib
import logging
import os
import re
import subprocess
import stat
import sys
import threading
import uuid
from contextlib import contextmanager

import numpy as np

import folder_paths

from .mesh_writers import WRITERS
from . import textured_writers as TW
from .polygon_topology import export_record, SUltraTexMeshAuto
from .ultratex import NODE_CLASS_MAPPINGS as _UT_NODES, NODE_DISPLAY_NAME_MAPPINGS as _UT_NAMES
from .parts import NODE_CLASS_MAPPINGS as _PARTS_NODES, NODE_DISPLAY_NAME_MAPPINGS as _PARTS_NAMES

log = logging.getLogger("s_tools")

WEB_DIRECTORY = "./js"
FORMATS = ["fbx", "obj", "glb"]
# Length of one unit in meters. OBJ has no units: it is written in the scene units of the target 3D app.
UNIT_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254}
SCENE_UNITS = list(UNIT_M)


def _source_m(input_units, save_units):
    """Meters per coordinate unit of the mesh. "m" (default): ComfyUI meshes / glTF. "scene": a unitless
    file (OBJ, PLY, STL) made in the scene units. A unit name ("mm" ...) is taken as is."""
    su = str(input_units or "m").strip().lower()
    if su == "scene":
        return UNIT_M[save_units]
    return UNIT_M.get(su, 1.0)


def _to_np(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
        if x.is_floating_point():
            x = x.float()
        x = x.cpu()
    return np.asarray(x)


def _mesh_items(mesh):
    v = _to_np(getattr(mesh, "vertices", None))
    f = _to_np(getattr(mesh, "faces", None))
    if v is None or f is None:
        raise ValueError("Save 3D: the input is not a mesh (no vertices/faces).")
    n = _to_np(getattr(mesh, "normals", None))
    uvs = _to_np(getattr(mesh, "uvs", None))
    tex = _to_np(getattr(mesh, "texture", None))
    vc = _to_np(getattr(mesh, "vertex_counts", None))
    fc = _to_np(getattr(mesh, "face_counts", None))
    if v.ndim == 2:
        v, f = v[None], f[None]
        n = n[None] if n is not None and n.ndim == 2 else n
        uvs = uvs[None] if uvs is not None and uvs.ndim == 2 else uvs
    if tex is not None and tex.ndim == 3:
        tex = tex[None]
    for i in range(v.shape[0]):
        nv = int(vc[i]) if vc is not None else v.shape[1]
        nf = int(fc[i]) if fc is not None else f.shape[1]
        normals = n[i, :nv].astype(np.float32) if n is not None else None
        uv = img = None
        if uvs is not None and tex is not None:
            uv = uvs[i, :nv].astype(np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]  # MESH / glTF V down -> OBJ / FBX V up
            img = _tex_u8(tex[min(i, tex.shape[0] - 1)])
        yield v[i, :nv].astype(np.float32), f[i, :nf].astype(np.int64), normals, uv, img


def _tex_u8(t):
    t = np.asarray(t)
    if t.dtype != np.uint8:
        t = np.clip(t.astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(t[..., :3])


def _trimesh_items(tm, source_topology=None):
    v = np.asarray(tm.vertices, dtype=np.float32)
    f = np.asarray(tm.faces, dtype=np.int64)
    n = np.asarray(tm.vertex_normals, dtype=np.float32) if len(v) else None
    visual = getattr(tm, "visual", None)
    uv = getattr(visual, "uv", None)
    mat = getattr(visual, "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if uv is not None and img is not None and len(uv) == len(v):
        item = (v, f, n, np.asarray(uv, dtype=np.float32), _tex_u8(np.asarray(img.convert("RGB"))))
        if source_topology is not None:
            item += (export_record(tm, source_topology),)
        yield item
    else:
        if source_topology is not None:
            raise ValueError("Save 3D: original topology requires the baked UV and texture.")
        yield v, f, n, None, None


_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _target(folder, filename_prefix):
    """Saves straight into the folder (no subfolders). Empty folder = ComfyUI output folder."""
    folder = (folder or "").strip().strip('"').strip()
    out_dir = os.path.normpath(os.path.expanduser(folder)) if folder else folder_paths.get_output_directory()
    os.makedirs(out_dir, exist_ok=True)
    name = (filename_prefix or "").replace("\\", "/").strip().strip("/").split("/")[-1]
    name = _BAD_CHARS.sub("_", name).strip(" .") or "ComfyUI"
    return out_dir, name


def _next_counter(out_dir, name):
    pat = re.compile(re.escape(name) + r"_(\d+)\.(?:fbx|obj|glb|png|mtl|s_tools\.lock)$", re.IGNORECASE)
    nums = [int(m.group(1)) for m in (pat.match(f) for f in os.listdir(out_dir)) if m]
    return max(nums, default=0) + 1


@contextmanager
def _reserve_name(out_dir, name, counter):
    """Reserve the complete basename, including texture/material sidecars.
    O_EXCL also protects concurrent cooperating ComfyUI processes.
    """
    while True:
        base = os.path.join(out_dir, f"{name}_{counter:02d}")
        marker = base + ".s_tools.lock"
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            counter += 1
            continue
        os.close(fd)
        try:
            if any(os.path.lexists(base + ext) for ext in (".fbx", ".obj", ".glb", ".png", ".mtl")):
                counter += 1
                continue
            yield base, counter
            return
        finally:
            os.unlink(marker)


# Cache by opaque result ID, never by a node number shared by workflows.
_LAST = {}
_LAST_MAX = 8
_LAST_LOCK = threading.Lock()


def _remember(items):
    result_id = uuid.uuid4().hex
    with _LAST_LOCK:
        _LAST[result_id] = items
        while len(_LAST) > _LAST_MAX:
            _LAST.pop(next(iter(_LAST)))
    return result_id


def _find_last(result_id):
    if not isinstance(result_id, str):
        return None
    with _LAST_LOCK:
        return _LAST.get(result_id)


def _write_items(items, format, filename_prefix, folder, save_units="mm", input_units="m"):
    """Keeps the real size in every format: FBX stores its unit, GLB is in meters, OBJ in the scene units."""
    if format not in WRITERS:
        raise ValueError(f"Save 3D: unknown format {format!r}")
    if save_units not in UNIT_M:
        raise ValueError(f"Save 3D: unknown save_units {save_units!r}")
    src_m = _source_m(input_units, save_units)
    writer = WRITERS[format]
    out_dir, name = _target(folder, filename_prefix)
    counter = _next_counter(out_dir, name)
    saved = []
    for item in items:
        vertices, faces, normals, uvs, texture = item[:5]
        polygon = item[5] if len(item) > 5 else None
        with _reserve_name(out_dir, name, counter) as (base, counter):
            path = base + "." + format
            unit = {}
            if format == "fbx":
                unit = {"unit_cm": src_m * 100.0}  # coordinates as they are, unit written into the file
            else:
                k = src_m if format == "glb" else src_m / UNIT_M[save_units]
                if k != 1.0:
                    vertices = (vertices.astype(np.float64) * k).astype(np.float32)
            if polygon is not None and format in ("fbx", "obj"):
                from .polygon_writers import write_polygon
                pv = polygon.vertices
                if format == "obj":
                    pv = pv * (src_m / UNIT_M[save_units])
                png = f"{name}_{counter:02d}.png"
                TW.save_png(os.path.join(out_dir, png), texture)
                write_polygon(path, name, pv, polygon.corners, polygon.sizes,
                              polygon.normals, polygon.uvs, png, **unit)
                log.info("Save 3D (original topology): %d vertices, %d polygons, %d quads",
                         len(pv), len(polygon.sizes), int((polygon.sizes == 4).sum()))
            elif texture is None:
                writer(path, name, vertices, faces, normals, **unit)
            elif format == "glb":
                TW.write_glb(path, name, vertices, faces, normals, uvs, texture)
            else:
                png = f"{name}_{counter:02d}.png"
                TW.save_png(os.path.join(out_dir, png), texture)
                {"obj": TW.write_obj, "fbx": TW.write_fbx}[format](path, name, vertices, faces, normals, uvs, png, **unit)
            if polygon is not None and format in ("fbx", "obj"):
                log.info("Save 3D: %s (%d vertices, %d original polygons)", path, len(polygon.vertices), len(polygon.sizes))
            else:
                log.info("Save 3D: %s (%d vertices, %d faces)", path, len(vertices), len(faces))
            saved.append(path)
        counter += 1
    return saved


class SSave3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "autosave": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                                        "tooltip": "Save the model on every run."}),
                "format": (FORMATS, {"default": "fbx"}),
                "filename_prefix": ("STRING", {"default": "ComfyUI",
                                               "tooltip": "File name. A counter is added: name_01.fbx, name_02.fbx ..."}),
                "folder": ("STRING", {"default": "",
                                      "tooltip": "Target folder (files go straight into it). Empty = ComfyUI output folder."}),
                "save_units": (SCENE_UNITS, {"default": "mm", "advanced": True,
                                              "tooltip": "Units of your 3D scene (3ds Max: Units Setup > System Unit). "
                                                         "OBJ has no units: it is written in these units, and an OBJ / PLY / STL "
                                                         "loaded into UltraTex is read in them. FBX and GLB keep the real size by themselves."}),
                "input_units": ("STRING", {"default": "m", "advanced": True,
                                            "tooltip": "Units of the mesh coordinates: m (ComfyUI 3D models) or the units output "
                                                       "of UltraTex Mesh connected here."}),
            },
            "optional": {
                "mesh": ("MESH", {"tooltip": "Mesh to save (e.g. after MeshSmoothNormals / DecimateMesh). A texture on it is saved too."}),
                "trimesh": ("TRIMESH", {"tooltip": "Textured mesh from UltraTex Bake (used when mesh is not connected)."}),
                "source_topology": ("S_POLYGON_SOURCE", {"tooltip": "Original OBJ/FBX polygons for lossless topology export."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "s_tools"
    DESCRIPTION = "Saves a mesh (with its texture, if any) as FBX, OBJ or GLB to the ComfyUI output folder or any folder."

    def save(self, autosave, format, filename_prefix, folder, save_units="mm", input_units="m", mesh=None,
             trimesh=None, unique_id=None, source_topology=None):
        if mesh is not None:
            items = list(_mesh_items(mesh))
        elif trimesh is not None:
            items = list(_trimesh_items(trimesh, source_topology))
        else:
            raise ValueError("Save 3D: connect mesh or trimesh.")
        input_units = input_units or "m"
        # Publish the token only for a successfully completed result. ComfyUI's
        # per-workflow node output state also restores it on tab switches.
        paths = _write_items(items, format, filename_prefix, folder, save_units, input_units) if autosave else ["autosave off"]
        result_id = _remember((items, input_units, filename_prefix))
        return {"ui": {"text": paths, "s_tools_result_id": [result_id]}}


class SMeshClay:
    """Plain grey clay look for previews: drops vertex colours / textures and the unlit flag."""

    # same look as the viewer's own "Clay" mode: #888888, roughness 0.9, metalness 0
    CLAY = {"base_color_factor": [0.2462, 0.2462, 0.2462, 1.0], "metallic_factor": 0.0,
            "roughness_factor": 0.9, "double_sided": True}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH", {"tooltip": "Mesh to show as grey clay (geometry is not changed)."})}}

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "clay"
    CATEGORY = "s_tools"
    DESCRIPTION = "Grey clay look for the 3D preview: removes colours and textures, keeps the geometry."

    def clay(self, mesh):
        out = copy.copy(mesh)
        for attr in ("vertex_colors", "texture", "metallic_roughness", "normal_map", "emissive"):
            if hasattr(out, attr):
                setattr(out, attr, None)
        if hasattr(out, "unlit"):
            out.unlit = False
        if hasattr(out, "occlusion_in_mr"):
            out.occlusion_in_mr = False
        out.material = dict(self.CLAY)
        return (out,)


class SLoadImageOptional:
    """Image upload that may stay empty. Empty -> no image and use = False,
    so a lazy switch downstream skips this branch."""

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif")
        try:
            files = sorted(f for f in os.listdir(input_dir)
                           if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(exts))
        except Exception:
            files = []
        return {
            "required": {
                "image": ([""] + files, {"image_upload": True, "default": "",
                                         "tooltip": "May stay empty: then this image is not used."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN")
    RETURN_NAMES = ("image", "use")
    FUNCTION = "load"
    CATEGORY = "s_tools"
    DESCRIPTION = ("Load Image that may stay empty. 'use' is True only when an image is loaded; "
                   "connect it to a switch so an empty slot is skipped.")

    @staticmethod
    def _path(image):
        if image is None or (isinstance(image, str) and not image.strip()):
            return None
        if not isinstance(image, str):
            raise ValueError("Load Image (optional): expected a filename.")
        path = folder_paths.get_annotated_filepath(image)
        try:
            if stat.S_ISREG(os.stat(path).st_mode):
                return path
        except (FileNotFoundError, NotADirectoryError):
            pass
        return None

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        # A stale filename is equivalent to an unused optional slot. This
        # explicit validator also bypasses ComfyUI's combo-membership check.
        try:
            cls._path(image)
        except (OSError, ValueError) as exc:
            return str(exc)
        return True

    @classmethod
    def IS_CHANGED(cls, image):
        path = cls._path(image)
        if path is None:
            return "unused"
        m = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    m.update(block)
        except (FileNotFoundError, NotADirectoryError):
            return "unused"
        return m.hexdigest()

    def load(self, image):
        path = self._path(image)
        if path is None:
            return (None, False)
        import torch
        from PIL import Image, ImageOps
        try:
            with Image.open(path) as img:
                img.seek(0)
                img = ImageOps.exif_transpose(img).convert("RGB")
                arr = np.asarray(img).astype(np.float32) / 255.0
        except (FileNotFoundError, NotADirectoryError):
            return (None, False)
        return (torch.from_numpy(arr)[None,], True)


def _optional_image_status(image):
    """UI existence probe, limited to ComfyUI media directories. None = unknown;
    never clear a selection on a permission error or invalid/outside path."""
    if not isinstance(image, str) or not image.strip():
        return None
    try:
        path = os.path.realpath(folder_paths.get_annotated_filepath(image))
        roots = [os.path.realpath(get()) for get in (folder_paths.get_input_directory,
                  folder_paths.get_output_directory, folder_paths.get_temp_directory)]
        def inside(root):
            try:
                return os.path.commonpath([os.path.normcase(root), os.path.normcase(path)]) == os.path.normcase(root)
            except ValueError:
                return False
        if not any(inside(root) for root in roots):
            return None
        return SLoadImageOptional._path(image) is not None
    except (OSError, ValueError):
        return None


# ---------- folder picker (native OS dialog, local server only) ----------

_PS_PICKER = r"""
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.ShowNewFolderButton = $true
$d.Description = 'Select folder'
if ($env:S_TOOLS_START -and (Test-Path -LiteralPath $env:S_TOOLS_START)) { $d.SelectedPath = $env:S_TOOLS_START }
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }
$owner.Dispose()
"""


def _run(cmd, env=None):
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    r = subprocess.run(cmd, capture_output=True, env=env, **kw)
    return r.stdout.decode("utf-8", "replace").lstrip("﻿").strip()


def _pick_folder_dialog(start):
    if sys.platform == "win32":
        env = dict(os.environ, S_TOOLS_START=start or "")
        return _run(["powershell", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass",
                     "-Command", _PS_PICKER], env=env)
    if sys.platform == "darwin":
        script = 'POSIX path of (choose folder with prompt "Select folder")'
        if start and os.path.isdir(start):
            esc = start.replace("\\", "\\\\").replace('"', '\\"')
            script = f'POSIX path of (choose folder with prompt "Select folder" default location (POSIX file "{esc}"))'
        return _run(["osascript", "-e", script])
    for cmd in (["zenity", "--file-selection", "--directory", f"--filename={(start or '').rstrip('/')}/"],
                ["kdialog", "--getexistingdirectory", start or "."]):
        try:
            return _run(cmd)
        except FileNotFoundError:
            continue
    raise RuntimeError("no folder dialog available (zenity/kdialog)")


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.post("/s_tools/optional_images")
    async def _s_tools_optional_images(request):
        try:
            data = await request.json()
            names = data.get("images")
            if not isinstance(names, list) or len(names) > 256 or any(
                not isinstance(name, str) or len(name) > 4096 for name in names
            ):
                return web.json_response({"error": "Invalid image list"}, status=400)
        except (ValueError, AttributeError, TypeError):
            return web.json_response({"error": "Invalid image list"}, status=400)
        status = await asyncio.to_thread(lambda: [_optional_image_status(name) for name in names])
        return web.json_response({"exists": status})

    @PromptServer.instance.routes.post("/s_tools/pick_folder")
    async def _s_tools_pick_folder(request):
        if request.remote not in ("127.0.0.1", "::1", "localhost"):
            return web.json_response({"error": "The folder dialog works only when ComfyUI runs on this computer."}, status=403)
        try:
            data = await request.json()
        except Exception:
            data = {}
        start = (data.get("start") or "").strip() or folder_paths.get_output_directory()
        try:
            path = await asyncio.to_thread(_pick_folder_dialog, start)
        except Exception as e:
            log.warning("s_tools: folder dialog failed: %s", e)
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"path": path})

    @PromptServer.instance.routes.post("/s_tools/save_now")
    async def _s_tools_save_now(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        last = _find_last(data.get("result_id"))
        if last is None:
            return web.json_response({"error": "Result unavailable. Run this workflow again, then press Save."}, status=404)
        try:
            items, input_units, executed_prefix = last
            # Linked names are resolved by ComfyUI at execution time. An unlinked
            # name can still be edited before pressing the manual Save button.
            prefix = data.get("filename_prefix", executed_prefix)
            paths = await asyncio.to_thread(_write_items, items, data.get("format") or "fbx",
                                            prefix or "", data.get("folder") or "",
                                            data.get("save_units") or "mm", input_units)
        except Exception as e:
            log.warning("s_tools: save failed: %s", e)
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"paths": paths})

    @PromptServer.instance.routes.get("/s_tools/output_dir")
    async def _s_tools_output_dir(request):
        return web.json_response({"path": os.path.normpath(folder_paths.get_output_directory())})
except Exception as e:  # the nodes still work without the dialog
    log.warning("s_tools: folder dialog route not registered: %s", e)


NODE_CLASS_MAPPINGS = {"SSave3D": SSave3D, "SMeshClay": SMeshClay, "SLoadImageOptional": SLoadImageOptional, **_UT_NODES, **_PARTS_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {"SSave3D": "Save 3D", "SMeshClay": "Mesh Clay",
                              "SLoadImageOptional": "Load Image (optional)", **_UT_NAMES, **_PARTS_NAMES}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# Unified UltraTex nodes; legacy nodes remain registered.
from .unified_bridge import NODE_CLASS_MAPPINGS as _UNIFIED_NODES, NODE_DISPLAY_NAME_MAPPINGS as _UNIFIED_NAMES
NODE_CLASS_MAPPINGS.update(_UNIFIED_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_UNIFIED_NAMES)
NODE_CLASS_MAPPINGS["SUltraTexMeshAuto"] = SUltraTexMeshAuto
NODE_DISPLAY_NAME_MAPPINGS["SUltraTexMeshAuto"] = "Path to a 3D model"

# Native UltraTex first-pass nodes.
from .native_match import NODE_CLASS_MAPPINGS as _MATCH_NODES, NODE_DISPLAY_NAME_MAPPINGS as _MATCH_NAMES
NODE_CLASS_MAPPINGS.update(_MATCH_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_MATCH_NAMES)

# Mesh upload is optional; the ordinary path widget always works.
try:
    from .mesh_upload import register as _register_mesh_upload
    _register_mesh_upload()
except Exception as e:
    log.warning('s_tools: mesh upload route not registered: %s', e)
