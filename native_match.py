"""UltraTex first pass using native ComfyUI sampling, no core patches.

Single reference inputs match the pinned VisualBruno sampler's PIL compositing,
per-tile VAE encoding, token masks and seeded atlas noise. Additional views keep
ComfyUI's view-aware conditioning. 1024px FLUX.2 only (the unified workflow).
"""
import math
import logging
import numpy as np
import torch
from PIL import Image

from .unified_bridge import ORDER, RES, _fit_photo

log = logging.getLogger('s_tools')
GRID = [(0, 0), (0, 2), (1, 0), (0, 1), (1, 1), (1, 2)]


def _white_pixels(rgba):
    im = Image.fromarray(np.asarray(rgba, dtype=np.uint8)).resize((RES, RES), Image.Resampling.BILINEAR)
    rgb = Image.new('RGB', im.size, (255, 255, 255))
    rgb.paste(im, mask=im.getchannel('A'))
    return torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0)[None]


def _small_undilated(rgba):
    # Native foreground_tokens performs the same one-token right/down dilation.
    # Use original RGBA, not the twice-resampled 1024 mask.
    im = Image.fromarray(np.asarray(rgba, dtype=np.uint8)).resize((RES//16, RES//16), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(im.getchannel('A')) > 0).float()


class SUltraTexMatchedConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        # Keep the original three optional inputs for older saved workflows.
        optional = {name: ('IMAGE',) for name in ('right', 'back', 'left')}
        optional.update({'use_' + name: ('BOOLEAN', {'forceInput': True}) for name in ('back', 'left', 'right')})
        optional.update({name + suffix: (typ, {'lazy': True})
                         for name in ('back', 'left', 'right')
                         for suffix, typ in (('_image', 'IMAGE'), ('_mask', 'MASK'))})
        return {'required': {'conditioning': ('CONDITIONING',), 'vae': ('VAE',), 'prep': ('ULTRATEX_PREP',)},
                'optional': optional}
    RETURN_TYPES = ('CONDITIONING',)
    FUNCTION = 'encode'
    CATEGORY = 's_tools/UltraTex'

    def check_lazy_status(self, conditioning, vae, prep, use_back=False, use_left=False, use_right=False, **kw):
        flags = {'back': use_back, 'left': use_left, 'right': use_right}
        return [name + suffix for name, enabled in flags.items() if enabled
                for suffix in ('_image', '_mask') if kw.get(name + suffix) is None]

    def encode(self, conditioning, vae, prep, right=None, back=None, left=None,
               use_back=False, use_left=False, use_right=False, **kw):
        from comfy.ldm.flux.model import views_to_grid
        import node_helpers
        if len(prep.normal_rgba) != 6:
            raise ValueError('UltraTex: six canonical views required')
        rgba = [prep.normal_rgba[i] for i in ORDER]
        # Raw VisualBruno world normals are already in the trained convention.
        # Native conditioner used a second Y flip to undo the bridge's first flip.
        normal_latents = torch.cat([vae.encode(_white_pixels(a)) for a in rgba], dim=0)
        masks = torch.stack([_small_undilated(a) for a in rgba])
        ref_latents = [views_to_grid(normal_latents, GRID), vae.encode(_white_pixels(prep.reference_rgba))]
        ref_masks = [views_to_grid(masks[:, None], GRID)[:, 0], _small_undilated(prep.reference_rgba)[None]]
        ref_views = [None, 0]
        # Same alignment and view IDs as the previous bridge, without creating
        # unused 1024px normal, mask and front tensors. Legacy aligned inputs
        # remain supported, but a connected raw reference takes precedence.
        aligned = {'back': back, 'left': left, 'right': right}
        for name, enabled, idx in (('back', use_back, 2), ('left', use_left, 1), ('right', use_right, 3)):
            if enabled:
                image, mask = kw.get(name + '_image'), kw.get(name + '_mask')
                if image is None or mask is None:
                    raise ValueError(f'UltraTex: {name} photo or mask missing')
                aligned[name] = _fit_photo(image, mask, prep.normal_rgba[idx, ..., 3] > 0)
        for idx, image in ((1, aligned['right']), (2, aligned['back']), (3, aligned['left'])):
            if image is None:
                continue
            # Extra references have no counterpart in the stock VisualBruno first pass.
            # Keep the existing native semantics (aligned photo, geometry mask, view ID).
            alpha = np.array(Image.fromarray(np.asarray(rgba[idx], dtype=np.uint8)).resize((RES, RES), Image.Resampling.BILINEAR).getchannel('A'))
            mask = torch.from_numpy(alpha.copy()).float()[None] / 255.0
            image = image[:1, ..., :3]
            mask = mask.to(image)
            if tuple(image.shape[1:3]) != (RES, RES):
                raise ValueError('UltraTex: extra reference must be 1024x1024')
            ref_latents.append(vae.encode(image * mask[..., None] + (1.0 - mask[..., None])))
            ref_masks.append(masks[idx:idx+1])
            ref_views.append(idx)
        background = vae.encode(torch.zeros((1, RES, RES, 3)))
        result = node_helpers.conditioning_set_values(conditioning, {
            'reference_latents': ref_latents, 'reference_latents_method': 'index',
            'view_grid': GRID, 'token_masks': {'target': masks, 'refs': ref_masks},
            'reference_views': ref_views, 'background_latent': background,
        })
        log.info('UltraTex native match: PIL RGB, per-tile VAE, original token masks; %d reference photos', len(ref_views)-1)
        return (result,)


def atlas_noise(latent, seed):
    # FLUX.2 has patch_size=1 in ComfyUI; target tensor is 128 latent channels.
    # VisualBruno draws the random sequence in [B, atlas tokens, C] order.
    from comfy.ldm.flux.model import grid_to_views
    if tuple(latent.shape) != (6, 128, RES//16, RES//16):
        raise ValueError(f'UltraTex native match: unexpected latent shape {tuple(latent.shape)}')
    _, c, h, w = latent.shape
    gen = torch.Generator(device='cpu').manual_seed(seed)
    noise = torch.randn((1, 6*h*w, c), generator=gen, dtype=torch.float32, device='cpu')
    grid = noise.reshape(1, 2*h, 3*w, c).permute(0, 3, 1, 2)
    return grid_to_views(grid, GRID, h, w).contiguous()


def uno_sigmas(steps):
    # R=1024, original UNO schedule length ((3R)//8)*((2R)//8)//256 = 384.
    seq = ((RES*3)//8)*((RES*2)//8)//256
    mu = .5 + (1.15-.5)*(seq-256)/(4096-256)
    t = torch.linspace(1., 0., steps+1, dtype=torch.float32)
    return math.exp(mu) / (math.exp(mu) + (1/t-1))


class SUltraTexMatchedSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',), 'positive': ('CONDITIONING',),
                            'latent_image': ('LATENT',), 'seed': ('INT', {'default': 42, 'min': 0, 'max': 0xffffffffffffffff}),
                            'steps': ('INT', {'default': 4, 'min': 1, 'max': 10000})}}
    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'sample'
    CATEGORY = 's_tools/UltraTex'

    def sample(self, model, positive, latent_image, seed, steps):
        import comfy.sample
        import comfy.samplers
        import comfy.utils
        import latent_preview
        latent = comfy.sample.fix_empty_latent_channels(model, latent_image['samples'], latent_image.get('downscale_ratio_spacial'), latent_image.get('downscale_ratio_temporal'))
        noise = atlas_noise(latent, seed)
        sigmas = uno_sigmas(steps)
        log.info('UltraTex native match: atlas noise seed=%d, Euler UNO sigmas=%s', seed, [round(x, 6) for x in sigmas.tolist()])
        callback = latent_preview.prepare_callback(model, steps)
        # Native CFGGuider, native Euler, native token dropping and DynamicVRAM.
        # No model monkey-patch and no independent denoising loop.
        result = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object('euler'), sigmas,
                                            positive, positive, latent, callback=callback,
                                            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
        out = dict(latent_image)
        out.pop('downscale_ratio_spacial', None)
        out.pop('downscale_ratio_temporal', None)
        out['samples'] = result
        return (out,)

NODE_CLASS_MAPPINGS = {'SUltraTexMatchedConditioning': SUltraTexMatchedConditioning,
                       'SUltraTexMatchedSampler': SUltraTexMatchedSampler}
NODE_DISPLAY_NAME_MAPPINGS = {'SUltraTexMatchedConditioning': 'UltraTex — matched native conditioning',
                              'SUltraTexMatchedSampler': 'UltraTex — native Euler / UNO / atlas noise'}
