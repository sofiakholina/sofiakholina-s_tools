"""Save Parts: splits a segmented mesh (per-face part ids, e.g. from P3-SAM) into one OBJ per part.

Files go to <source folder>/<source name>_parts/<source name>_part_NN.obj, in the coordinates of the mesh
as it came in (no scaling, no centering). Files of a previous run in that folder are moved to its _to_delete.
Classic node API, numpy only.
"""

import os
import shutil
import time

import numpy as np

_FIELDS = ("part_id", "face_ids", "label", "labels")


def _to_np(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x)


def _face_labels(mesh, field):
    names = [field] + [f for f in _FIELDS if f != field]
    for holder in ("face_attributes", "metadata"):
        d = getattr(mesh, holder, None)
        if isinstance(d, dict):
            for n in names:
                if n in d and d[n] is not None:
                    a = _to_np(d[n]).reshape(-1)
                    if len(a) == len(mesh.faces):
                        return a.astype(np.int64)
    return None


def _fill_unassigned(f, labels, nverts, min_faces=50):
    """Faces left without a part (P3-SAM leaves them where no prompt landed). A connected patch of them that
    touches at most one part (a leg, a handle) becomes its own part; patches between several parts (border
    strips) and specks join the neighbouring part (_grow). Returns (labels, number of new parts, [])."""
    lab = labels.copy()
    un = lab < 0
    if not un.any():
        return lab, 0, []
    new = 0
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        return lab, 0, []
    ui = np.where(un)[0]
    fu = f[ui]
    rows = np.repeat(np.arange(len(ui)), 3)
    cols = len(ui) + fu.reshape(-1)
    n = len(ui) + nverts
    g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    fcomp = comp[:len(ui)]
    # labelled parts touching each vertex
    lf = np.where(~un)[0]
    pv = np.unique(np.c_[f[lf].reshape(-1), np.repeat(lab[lf], 3)], axis=0)
    nxt = int(lab.max()) + 1 if lf.size else 0
    order = np.argsort(fcomp, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(fcomp[order])) + 1, len(order)]
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        members = order[s0:s1]
        if len(members) < min_faces:
            continue
        verts = np.unique(fu[members].reshape(-1))
        touch = np.unique(pv[np.isin(pv[:, 0], verts), 1])
        if len(touch) <= 1:
            lab[ui[members]] = nxt
            nxt += 1
            new += 1
    return lab, new, []


def _grow(f, lab, v=None, small=()):
    nverts = int(f.max()) + 1
    for _ in range(10000):
        un = lab < 0
        if not un.any():
            break
        vlab = np.full(nverts, -1, dtype=np.int64)
        lf = np.where(~un)[0]
        vlab[f[lf].reshape(-1)] = np.repeat(lab[lf], 3)
        idx = np.where(un)[0]
        best = vlab[f[idx]].max(axis=1)
        sel = best >= 0
        if not sel.any():
            break
        lab[idx[sel]] = best[sel]
    if (lab < 0).any() and v is not None and (lab >= 0).any():
        from scipy.spatial import cKDTree
        cen = v[f].mean(axis=1)
        ok = lab >= 0
        tree = cKDTree(cen[ok])
        bad = np.where(~ok)[0]
        _, j = tree.query(cen[bad])
        lab[bad] = lab[np.where(ok)[0][j]]
    return lab


def _write_obj(path, v, f):
    used = np.unique(f)
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    vv = v[used]
    ff = remap[f] + 1
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# s_tools Save Parts\n")
        np.savetxt(fh, vv, fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, ff, fmt="f %d %d %d")
    return len(vv), len(ff)


class SSaveParts:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": ("TRIMESH", {"tooltip": "Segmented mesh with a part id per face (P3-SAM Segment Mesh output)."}),
                "source_path": ("STRING", {"default": "",
                                           "tooltip": "Path to the source model. Parts go to <its folder>/<name>_parts."}),
            },
            "optional": {
                "field": ("STRING", {"default": "part_id", "advanced": True,
                                     "tooltip": "Name of the per-face part id attribute."}),
                "fill_unassigned": ("BOOLEAN", {"default": True, "advanced": True,
                                                "tooltip": "Faces without a part: separate shells (legs, handles) become own parts, "
                                                           "the rest joins the neighbouring part. Off = one _unassigned.obj."}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("folder", "part_count")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "s_tools"
    DESCRIPTION = "Splits a segmented mesh into parts and saves each part as a separate OBJ next to the source model."

    def save(self, mesh, source_path, field="part_id", fill_unassigned=True):
        if isinstance(mesh, (list, tuple)):
            mesh = mesh[0]
        src = str(source_path or "").strip().strip('"')
        if not src:
            raise ValueError("Save Parts: source_path is empty.")
        labels = _face_labels(mesh, field or "part_id")
        if labels is None:
            raise ValueError("Save Parts: the mesh has no per-face part ids ('%s')." % field)
        v = _to_np(mesh.vertices).astype(np.float64)
        f = _to_np(mesh.faces).astype(np.int64)
        n_new = 0
        n_un = int((labels < 0).sum())
        if fill_unassigned and n_un:
            labels, n_new, small = _fill_unassigned(f, labels, len(v))
            labels = _grow(f, labels, v, small)
        stem = os.path.splitext(os.path.basename(src))[0]
        out = os.path.join(os.path.dirname(os.path.abspath(src)), stem + "_parts")
        os.makedirs(out, exist_ok=True)
        old = [n for n in os.listdir(out) if os.path.isfile(os.path.join(out, n))]
        if old:
            trash = os.path.join(out, "_to_delete", time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(trash, exist_ok=True)
            for n in old:
                shutil.move(os.path.join(out, n), os.path.join(trash, n))
        ids = [i for i in np.unique(labels) if i >= 0]
        lines = []
        for k, i in enumerate(ids, 1):
            nv, nf = _write_obj(os.path.join(out, "%s_part_%02d.obj" % (stem, k)), v, f[labels == i])
            lines.append("part_%02d: %d faces" % (k, nf))
        if np.any(labels < 0):
            nv, nf = _write_obj(os.path.join(out, "%s_unassigned.obj" % stem), v, f[labels < 0])
            lines.append("unassigned: %d faces" % nf)
        head = "%d parts -> %s" % (len(ids), out)
        if fill_unassigned and n_un:
            head += "\n(%d faces without a part: %d separate shells became parts, the rest joined neighbours)" % (n_un, n_new)
        lines.insert(0, head)
        return {"ui": {"text": ["\n".join(lines)]}, "result": (out, len(ids))}


NODE_CLASS_MAPPINGS = {"SSaveParts": SSaveParts}
NODE_DISPLAY_NAME_MAPPINGS = {"SSaveParts": "Save Parts"}
