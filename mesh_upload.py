"""Stream mesh uploads to the input directory without changing ComfyUI's upload limit."""
import asyncio
import hashlib
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

from aiohttp import web
import folder_paths

_EXT = {'.obj', '.fbx', '.glb', '.ply', '.stl'}
log = logging.getLogger('s_tools')


async def upload_mesh(request):
    name = request.query.get('name', '')
    # Never accept paths or Windows special file names from the client.
    if (not name or name in ('.', '..') or len(name.encode('utf-8')) > 240
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or name.endswith(('.', ' ')) or Path(name).suffix.lower() not in _EXT
            or re.match(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', name, re.I)):
        return web.json_response({'error': 'Invalid mesh filename'}, status=400)
    if request.content_type != 'application/octet-stream' or request.headers.get('Content-Encoding', 'identity') != 'identity':
        return web.json_response({'error': 'Expected a mesh file'}, status=415)
    size = request.content_length
    if size is None or size <= 0:
        return web.json_response({'error': 'Missing or empty file'}, status=400)
    root = Path(folder_paths.get_input_directory()).resolve()
    base = root / '3d'
    base.mkdir(exist_ok=True)
    if base.resolve().parent != root or base.is_symlink():
        return web.json_response({'error': 'Invalid input folder'}, status=400)
    if shutil.disk_usage(base).free < size:
        return web.json_response({'error': 'Not enough disk space'}, status=507)
    tmp = None
    try:
        digest = hashlib.sha256()
        count = 0
        with tempfile.NamedTemporaryFile(dir=base, prefix='.mesh-', suffix='.part', delete=False) as out:
            tmp = Path(out.name)
            async for chunk in request.content.iter_chunked(1024 * 1024):
                count += len(chunk)
                if count > size:
                    return web.json_response({'error': 'Upload size mismatch'}, status=400)
                out.write(chunk)
                digest.update(chunk)
        if count != size:
            return web.json_response({'error': 'Incomplete upload'}, status=400)
        # Content-addressed directories keep the original model name without overwriting
        # a different model with the same filename. No caller-supplied directory.
        dest_dir = base / digest.hexdigest()
        dest_dir.mkdir(exist_ok=True)
        if dest_dir.is_symlink() or dest_dir.resolve().parent != base.resolve():
            return web.json_response({'error': 'Invalid upload folder'}, status=400)
        dest = dest_dir / name
        if dest.is_symlink():
            return web.json_response({'error': 'Invalid upload target'}, status=400)
        os.replace(tmp, dest)
        tmp = None
        return web.json_response({'path': dest.relative_to(root).as_posix()})
    except (OSError, ValueError, asyncio.TimeoutError) as exc:
        log.warning('Mesh upload failed: %s', exc)
        return web.json_response({'error': 'Upload failed; check disk space and connection'}, status=500)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def register():
    from server import PromptServer
    PromptServer.instance.routes.post('/s_tools/upload_mesh')(upload_mesh)
