// Use a local path when exposed; otherwise stream to input/3d. No viewer hooks.
import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

const supported = /\.(obj|fbx|glb|ply|stl)$/i;
function notify(severity, detail) {
  try { app.extensionManager.toast.add({severity, summary: 'Load 3D', detail, life: 6000}); }
  catch { console.warn('[s_tools mesh drop]', detail); }
}
function pathWidget(node) { return node.widgets?.find(w => w.name === 'mesh_path'); }
function setup(node) {
  if (node.__s_tools_mesh_drop || !pathWidget(node)) return;
  node.__s_tools_mesh_drop = true;
  let busy = false;
  async function upload(file) {
    if (!supported.test(file?.name || '')) { notify('warn', 'OBJ / FBX / GLB / PLY / STL'); return; }
    if (busy) { notify('warn', 'Upload in progress.'); return; }
    const w = pathWidget(node);
    if (!w) return;
    const previous = w.value;
    busy = true;
    try {
      let path;
      // Legacy Electron may expose File.path. Only use it on a local server.
      const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
      if (local && typeof file.path === 'string' && /^(?:[A-Za-z]:[\\/]|\\\\|\/)/.test(file.path) && supported.test(file.path)) {
        path = file.path;
      } else {
        const response = await api.fetchApi(`/s_tools/upload_mesh?name=${encodeURIComponent(file.name)}`, {
          method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
        if (typeof data.path !== 'string' || !/^3d\/[a-f0-9]{64}\/[^\\/]+$/.test(data.path) || !supported.test(data.path)) throw new Error('Unexpected upload response');
        path = data.path;
      }
      // Preserve manual edits made during an asynchronous upload.
      if (pathWidget(node) !== w || w.value !== previous || !node.graph) return;
      w.value = path;
      w.callback?.(w.value);
      node.graph?.change?.();
      node.setDirtyCanvas?.(true, true);
      notify('success', file.name);
    } catch (e) { notify('error', `Upload failed: ${e.message}`); }
    finally { busy = false; }
  }
  const oldOver = node.onDragOver;
  const oldDrop = node.onDragDrop;
  node.onDragOver = function(event) {
    const dt = event?.dataTransfer;
    if (dt?.files?.length && Array.from(dt.files).some(f => supported.test(f.name))) return true;
    // During dragover browsers hide file names until the drop itself.
    if (!dt?.files?.length && Array.from(dt?.types || []).includes('Files')) return true;
    return oldOver?.call(this, event) || false;
  };
  node.onDragDrop = async function(event) {
    const files = Array.from(event?.dataTransfer?.files || []);
    const models = files.filter(f => supported.test(f.name));
    if (!models.length) return await oldDrop?.call(this, event) || false;
    event.preventDefault?.();
    if (models.length !== 1) { notify('warn', 'Drop one model at a time.'); return true; }
    await upload(models[0]);
    return true; // Consume this drop even if upload failed; no extra native node.
  };
  const button = node.addWidget('button', 'Choose or drop model', null, () => {
    const input = document.createElement('input');
    input.type = 'file'; input.accept = '.obj,.fbx,.glb,.ply,.stl';
    input.onchange = () => { if (input.files?.[0]) void upload(input.files[0]); };
    input.click();
  }, {serialize: false});
  if (button) button.serialize = false;
}
app.registerExtension({name: 's_tools.mesh_drop', nodeCreated(node) {
  if ((node.comfyClass || node.type) === 'SUltraTexMeshAuto') setup(node);
}});
