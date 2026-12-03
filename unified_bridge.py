"""View conversion and photo alignment for ComfyUI and VisualBruno UltraTex.
Legacy bridge nodes remain available for saved workflows.
"""
import numpy as np
import torch
from PIL import Image

# VisualBruno: front,left,back,right,top,bottom.
# Native:      front,right,back,left,top,bottom.
ORDER = [0, 3, 2, 1, 4, 5]
RES = 1024


def _resize_rgba(rgba, size=RES, method=Image.Resampling.BILINEAR):
    return np.array(Image.fromarray(np.asarray(rgba, dtype=np.uint8)).resize((size, size), method))


def _rgb_mask(rgba):
    x = torch.from_numpy(np.ascontiguousarray(rgba)).float() / 255.0
    return x[..., :3], x[..., 3]


def _fit_photo(image, mask, silhouette):
    # Same bounding-box fit as VisualBruno prep.align_reference (MIT).
    # https://github.com/visualbruno/ComfyUI-UltraTex/blob/1f2392308e7d08374cb1c3844afe7e3ee2fadbe0/ultratex_core/prep.py
    rgb = np.clip(image[0, ..., :3].detach().cpu().float().numpy() * 255 + .5, 0, 255).astype(np.uint8)
    a = np.clip(mask[0].detach().cpu().float().numpy() * 255 + .5, 0, 255).astype(np.uint8)
    if a.shape != rgb.shape[:2]:
        a = np.asarray(Image.fromarray(a).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR))
    ys, xs = np.nonzero(a > 8)
    fy, fx = np.nonzero(silhouette)
    if not len(xs) or not len(fx):
        raise ValueError('UltraTex: empty photo mask or geometry silhouette')
    ref = Image.fromarray(np.dstack((rgb, a))).crop((xs.min(), ys.min(), xs.max()+1, ys.max()+1))
    k = RES / silhouette.shape[0]
    x0, x1, y0, y1 = fx.min()*k, (fx.max()+1)*k, fy.min()*k, (fy.max()+1)*k
    scale = min((x1-x0)/ref.width, (y1-y0)/ref.height)
    w, h = max(1, round(ref.width*scale)), max(1, round(ref.height*scale))
    ref = ref.resize((w,h), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (RES,RES), (0,0,0,0))
    canvas.paste(ref, (round(x0+(x1-x0-w)/2), round(y0+(y1-y0-h)/2)))
    white = Image.new('RGB', canvas.size, (255,255,255))
    white.paste(canvas, mask=canvas.getchannel('A'))
    return torch.from_numpy(np.array(white)).float()[None]/255.0


class UltraTexUnifiedViews:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'prep': ('ULTRATEX_PREP',), 'views': ('IMAGE',)}}
    RETURN_TYPES = ('IMAGE','IMAGE')
    RETURN_NAMES = ('views_for_bake','preview_atlas')
    FUNCTION = 'convert'
    CATEGORY = 's_tools/UltraTex'

    def convert(self, prep, views):
        if tuple(views.shape[:3]) != (6,RES,RES):
            raise ValueError(f'UltraTex: expected six 1024x1024 views, got {tuple(views.shape)}')
        x = views[ORDER,...,:3]
        m = np.stack([_resize_rgba(v)[...,3] > 0 for v in prep.normal_rgba])
        mask = torch.from_numpy(m).to(device=x.device, dtype=x.dtype)[...,None]
        x = x*mask+(1-mask)
        atlas = torch.cat([torch.cat([x[i] for i in row],dim=1) for row in ((0,1,3),(2,4,5))],dim=0)[None]
        return x, atlas




class UltraTexUnifiedPrep:
    @classmethod
    def INPUT_TYPES(cls):
        required = {"prep": ("ULTRATEX_PREP",)}
        required.update({"use_" + name: ("BOOLEAN", {"forceInput": True}) for name in ("back", "left", "right")})
        optional = {name + suffix: (typ, {"lazy": True}) for name in ("back", "left", "right") for suffix, typ in (("_image", "IMAGE"), ("_mask", "MASK"))}
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "MASK", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("normals", "masks", "front", "front_mask", "back", "left", "right")
    FUNCTION = "convert"
    CATEGORY = "s_tools/UltraTex"

    def check_lazy_status(self, prep, use_back, use_left, use_right, **kw):
        flags = {"back": use_back, "left": use_left, "right": use_right}
        return [name + suffix for name, enabled in flags.items() if enabled
                for suffix in ("_image", "_mask") if kw.get(name + suffix) is None]

    def convert(self, prep, use_back, use_left, use_right, **kw):
        if prep.normal_rgba.shape[0] != 6:
            raise ValueError("UltraTex: expected six canonical views")
        tiles = np.stack([_resize_rgba(prep.normal_rgba[i]) for i in ORDER])
        normals, masks = _rgb_mask(tiles)
        normals = normals.clone()
        normals[..., 1] = 1.0 - normals[..., 1]
        front, front_mask = _rgb_mask(_resize_rgba(prep.reference_rgba))
        aligned = []
        for name, enabled, idx in (("back", use_back, 2), ("left", use_left, 1), ("right", use_right, 3)):
            if not enabled:
                aligned.append(None)
                continue
            image, mask = kw.get(name + "_image"), kw.get(name + "_mask")
            if image is None or mask is None:
                raise ValueError(f"UltraTex: {name} photo or mask missing")
            aligned.append(_fit_photo(image, mask, prep.normal_rgba[idx, ..., 3] > 0))
        return normals, masks, front[None], front_mask[None], *aligned

NODE_CLASS_MAPPINGS = {"SUltraTexUnifiedPrep": UltraTexUnifiedPrep, "SUltraTexUnifiedViews": UltraTexUnifiedViews}
NODE_DISPLAY_NAME_MAPPINGS = {"SUltraTexUnifiedPrep": "UltraTex — aligned native conditions", "SUltraTexUnifiedViews": "UltraTex — views for SUltraTexBake"}
