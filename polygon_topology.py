"""Polygon-preserving mesh import/export for the unified UltraTex workflow.
The triangle mesh remains the computational mesh. OBJ/FBX source polygons are
kept separately and are never guessed by merging triangles after baking.
No global patches to ComfyUI. A split polygon is constrained before UV packing.
"""
from dataclasses import dataclass
import logging
import os
import numpy as np

from .ultratex import _resolve, _readable, _stem, _units
from . import fbx_reader as F

log = logging.getLogger('s_tools')
UV_MODES = ['New UV', 'Keep your UV']
UV_TOL = 1e-6


def _fail(message):
    raise ValueError('UltraTex: ' + message)


def _keys(v):
    return [tuple(map(float, p)) for p in np.asarray(v, dtype=np.float32)]


def _require_uv(mesh, source=None):
    """Only check that UV coordinates are present and readable. Authored
    layouts are the user's responsibility; never scan or replace them."""
    uv = getattr(getattr(mesh, 'visual', None), 'uv', None)
    if uv is None or (source is not None and not source.uv_complete):
        _fail('No complete UVs. Select New UV.')
    uv = np.asarray(uv)
    if uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
        _fail('Invalid UV coordinates. Select New UV.')
    return uv


@dataclass
class PolygonSource:
    vertices: np.ndarray
    corners: np.ndarray  # flattened original polygon corner -> original vertex
    sizes: np.ndarray
    match_vertices: np.ndarray
    uv_complete: bool
    tri_corners: np.ndarray | None = None
    owner: np.ndarray | None = None
    expected_faces: np.ndarray | None = None
    expected_uv: np.ndarray | None = None
    expected_vertices: np.ndarray | None = None
    corner_normals: np.ndarray | None = None

    @property
    def starts(self):
        return np.r_[0, np.cumsum(self.sizes)[:-1]]

    def validate(self):
        if not len(self.sizes) or np.any(self.sizes < 3) or self.sizes.sum() != len(self.corners):
            _fail('Invalid source polygons')
        if not np.isfinite(self.vertices).all() or np.any(self.corners < 0) or np.any(self.corners >= len(self.vertices)):
            _fail('Invalid source vertices or indices')


def _obj(path):
    verts, polys, tex = [], [], []
    normals, normal_ids = [], []
    complete = True
    pending = ''
    with open(path, encoding='utf-8-sig', errors='replace') as stream:
        for raw in stream:
            line = (pending + raw.split('#',1)[0].strip()).strip()
            if line.endswith('\\'):
                pending = line[:-1] + ' '
                continue
            pending = ''
            p = line.split()
            if not p:
                continue
            if p[0] == 'v':
                verts.append([float(x) for x in p[1:4]])
            elif p[0] == 'vt':
                tex.append([float(x) for x in p[1:3]])
            elif p[0] == 'vn':
                try:
                    row = [float(x) for x in p[1:4]]
                    normals.append(row if len(row) == 3 else [np.nan]*3)
                except ValueError:
                    normals.append([np.nan]*3)
            elif p[0] == 'f':
                face = []
                for token in p[1:]:
                    parts = token.split('/')
                    v = int(parts[0])
                    if v == 0:
                        _fail('OBJ vertex index cannot be zero')
                    face.append(v-1 if v>0 else len(verts)+v)
                    try:
                        ni = int(parts[2]) if len(parts)>2 and parts[2] else 0
                        ni = ni-1 if ni>0 else (len(normals)+ni if ni<0 else -1)
                    except ValueError:
                        ni = -1
                    normal_ids.append(ni)
                    if len(parts)<2 or not parts[1]:
                        complete = False
                    else:
                        ti=int(parts[1]); ti=ti-1 if ti>0 else len(tex)+ti
                        if int(parts[1])==0 or ti<0 or ti>=len(tex):
                            complete=False
                        else:
                            uv=np.asarray(tex[ti])
                            if uv.shape!=(2,) or not np.isfinite(uv).all():
                                complete=False
                polys.append(face)
    if pending:
        _fail('Incomplete OBJ line')
    v = np.asarray(verts, dtype=np.float64).reshape(-1,3)
    s = PolygonSource(v, np.asarray([i for p in polys for i in p],dtype=np.int64),
                      np.asarray([len(p) for p in polys],dtype=np.int64), v, complete and bool(tex))
    if normals:
        ids = np.asarray(normal_ids, dtype=np.int64)
        good = (ids >= 0) & (ids < len(normals))
        s.corner_normals = np.full((len(ids), 3), np.nan)
        s.corner_normals[good] = np.asarray(normals)[ids[good]]
    s.validate()
    return s


def _fbx(path):
    # Use the same axis/unit/transform helpers as the existing s_tools FBX reader.
    root=F.parse(path); gs,models,geos,connections=F._scene_parts(root)
    unit=float((gs.get('UnitScaleFactor') or [1.0])[0])/100.0
    axes=F._axis_matrix(gs)
    parents, links={},{}
    for child, par in connections:
        if child in geos and par in models:
            if child in links and links[child]!=par: _fail('FBX has geometry instances; export as separate meshes')
            links[child]=par
        elif child in models: parents[child]=par
    cache={}
    def world(mid, seen=()):
        if mid in cache: return cache[mid]
        if mid in seen: _fail('Cyclic FBX hierarchy')
        m=F._local(F._props70(models[mid])); p=parents.get(mid)
        if p in models: m=world(p,seen+(mid,))@m
        cache[mid]=m; return m
    vertices=[]; polys=[]; normal_parts=[]; base=0; complete=True
    for gid,g in geos.items():
        raw=F._arr(g,'Vertices'); pvi=F._arr(g,'PolygonVertexIndex')
        if raw is None or pvi is None or not len(pvi): continue
        v=np.asarray(raw,dtype=np.float64).reshape(-1,3); pvi=np.asarray(pvi,dtype=np.int64).ravel()
        ends=pvi<0; ctrl=np.where(ends,~pvi,pvi)
        if not ends[-1] or np.any(ctrl<0) or np.any(ctrl>=len(v)): _fail('Invalid FBX indices')
        mat=np.eye(4); mid=links.get(gid)
        if mid in models: mat=world(mid)@F._geometric(F._props70(models[mid]))
        wv=(np.c_[v,np.ones(len(v))]@mat.T)[:,:3]@axes.T*unit
        vertices.append(wv)
        mirror=np.linalg.det(mat[:3,:3])*np.linalg.det(axes)<0
        # Preserve authored per-corner normals through UV welding. Invalid or
        # unsupported entries remain missing, to be repaired from geometry later.
        try:
            layer = g.find('LayerElementNormal')
            n = F._layer(g,'LayerElementNormal','Normals','NormalsIndex',len(v),ctrl)
            if n is not None:
                n = np.asarray(n,dtype=np.float64)
                ni = F._arr(layer,'NormalsIndex') if layer is not None else None
                if ni is not None and np.any(np.asarray(ni)<0):
                    # The shared FBX reader replaces -1 by index zero. Do not
                    # mistake that placeholder for an authored normal.
                    from . import fbx_reader as _F
                    mapping = _F._str(layer,'MappingInformationType','ByPolygonVertex')
                    bad = np.asarray(ni).ravel()<0
                    if mapping == 'ByPolygonVertex' and len(bad)==len(ctrl): n[bad]=np.nan
                    elif mapping in ('ByVertice','ByVertex','ByControlPoint') and len(bad)==len(v): n[bad[ctrl]]=np.nan
                    else: n=None
                if n is not None and n.shape==(len(ctrl),3):
                    n = n @ np.linalg.inv(mat[:3,:3]) @ axes.T
                else: n=None
        except (ValueError, IndexError, TypeError, np.linalg.LinAlgError):
            n=None
        if n is None: n=np.full((len(ctrl),3),np.nan)
        start=0
        for stop in np.nonzero(ends)[0]:
            poly=ctrl[start:stop+1]+base
            polys.append(poly[::-1] if mirror else poly)
            part=n[start:stop+1]
            normal_parts.append(part[::-1] if mirror else part)
            start=stop+1
        uv_layer=g.find('LayerElementUV'); uv_idx=F._arr(uv_layer,'UVIndex') if uv_layer is not None else None
        if uv_layer is None or (uv_idx is not None and np.any(np.asarray(uv_idx)<0)):
            complete=False
        else:
            try:
                uv=F._layer(g,'LayerElementUV','UV','UVIndex',len(v),ctrl)
                complete &= uv is not None and len(uv)==len(ctrl) and np.isfinite(uv).all()
            except (ValueError, IndexError, TypeError): complete=False
        base+=len(v)
    if not vertices: _fail('No polygon mesh in FBX')
    v=np.vstack(vertices)
    # Existing fbx_reader.to_obj writes float32 positions with seven decimals.
    match=np.round(v.astype(np.float32).astype(np.float64),7)
    s=PolygonSource(v,np.concatenate(polys).astype(np.int64),np.array([len(p) for p in polys],dtype=np.int64),match,complete)
    s.corner_normals=np.concatenate(normal_parts)
    s.validate(); return s


def source_for(path):
    ext=os.path.splitext(path)[1].lower()
    return _obj(path) if ext=='.obj' else _fbx(path) if ext=='.fbx' else None


def bind_triangles(source, vertices, faces):
    """Match the actual triangles from the established loader; never guess topology
    from proximity or merge arbitrary adjacent triangles. Reject ambiguous mappings."""
    sk=_keys(source.match_vertices); wk=_keys(vertices)
    by_pos={}; per_poly=[]
    for i,(start,count) in enumerate(zip(source.starts,source.sizes)):
        lookup={}
        for c in range(int(start),int(start+count)):
            k=sk[source.corners[c]]
            if k in lookup: _fail('Repeated vertices in source polygon')
            lookup[k]=c; by_pos.setdefault(k,set()).add(i)
        per_poly.append(lookup)
    faces=np.asarray(faces,dtype=np.int64)
    tc=np.empty_like(faces); owner=np.empty(len(faces),np.int64)
    grouped=[[] for _ in source.sizes]
    for j,f in enumerate(faces):
        ks=[wk[int(i)] for i in f]
        candidates=by_pos.get(ks[0],set()) & by_pos.get(ks[1],set()) & by_pos.get(ks[2],set())
        if len(candidates)!=1:
            _fail('Cannot match triangles to source polygons; topology export stopped')
        p=next(iter(candidates)); owner[j]=p; tc[j]=[per_poly[p][k] for k in ks]; grouped[p].append(tc[j])
    for p,(start,n) in enumerate(zip(source.starts,source.sizes)):
        start,n=int(start),int(n); tris=grouped[p]
        if len(tris)!=n-2: _fail('Source polygon triangle count changed on import')
        # Every original directed edge must occur once; internal diagonals cancel.
        edge={}
        for t in tris:
            for a,b in zip(t,np.roll(t,-1)):
                a,b=int(a),int(b)
                if a==b: _fail('Degenerate triangle')
                k=(min(a,b),max(a,b)); edge[k]=edge.get(k,0)+(1 if a<b else -1)
        boundary={}
        for a in range(start,start+n):
            b=start+(a-start+1)%n; boundary[(min(a,b),max(a,b))]=1 if a<b else -1
        if {k:v for k,v in edge.items() if v}!=boundary:
            _fail('Source polygon boundary or winding changed on import')
    source.tri_corners=tc; source.owner=owner


def corner_values(source, values, *, tolerance=UV_TOL):
    flat=np.asarray(values).reshape(len(source.tri_corners)*3,-1)
    ids=source.tri_corners.ravel(); n=len(source.corners)
    lo=np.full((n,flat.shape[1]),np.inf); hi=np.full_like(lo,-np.inf)
    np.minimum.at(lo,ids,flat); np.maximum.at(hi,ids,flat)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all(): _fail('Missing source polygon corner coordinates')
    split=np.any(hi-lo>tolerance,axis=1)
    return lo,split


def polygon_chart_labels(labels, owners, adjacency, face_areas):
    """Assign a whole polygon to one existing PEC chart, preferring the chart
    already covering most of its 3D area. Do not isolate every cut polygon.
    Then separate disconnected remnants; polygon interiors never form seams.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    labels=np.asarray(labels,dtype=np.int64); owners=np.asarray(owners,dtype=np.int64)
    n=int(owners.max())+1
    lo=np.full(n,np.iinfo(np.int64).max,dtype=np.int64); hi=np.full(n,-1,dtype=np.int64)
    np.minimum.at(lo,owners,labels); np.maximum.at(hi,owners,labels)
    cut=int(np.count_nonzero(lo!=hi))
    if cut:
        order=np.lexsort((labels,owners)); op=owners[order]; cl=labels[order]
        start=np.r_[0,np.flatnonzero((op[1:]!=op[:-1])|(cl[1:]!=cl[:-1]))+1]
        p,c=op[start],cl[start]
        area=np.add.reduceat(np.asarray(face_areas,dtype=np.float64)[order],start)
        ranked=np.lexsort((c,-area,p)); first=np.r_[True,p[ranked][1:]!=p[ranked][:-1]]
        best=ranked[first]; chosen=np.full(n,-1,dtype=np.int64); chosen[p[best]]=c[best]
        labels=chosen[owners]
    adjacency=np.asarray(adjacency,dtype=np.int64)
    src=np.repeat(np.arange(len(labels)),adjacency.shape[1]); dst=adjacency.ravel()
    valid=dst>=0; src,dst=src[valid],dst[valid]; same=labels[src]==labels[dst]
    g=coo_matrix((np.ones(int(same.sum()),np.uint8),(src[same],dst[same])),shape=(len(labels),len(labels))).tocsr()
    _,comp=connected_components(g,directed=False)
    # Check that all triangles of every original polygon still share a chart.
    lo.fill(np.iinfo(np.int64).max); hi.fill(-1); np.minimum.at(lo,owners,comp); np.maximum.at(hi,owners,comp)
    if np.any(lo!=hi): _fail('Source polygon has disconnected UVs')
    return comp.astype(np.int64),cut


def _valid_chart(uv, faces, ff, boundary_test):
    if not np.isfinite(uv).all(): return False
    a,b,c=np.asarray(uv)[faces].transpose(1,0,2); d,e=b-a,c-a
    area=d[:,0]*e[:,1]-d[:,1]*e[:,0]
    if np.any(np.abs(area)<=1e-14) or (np.any(area>0) and np.any(area<0)): return False
    return not boundary_test(uv,faces,ff)


def _chart_geometry(rows, faces, vertices, adjacency):
    ids, inv = np.unique(faces[rows], return_inverse=True)
    local = inv.reshape(-1, 3).astype(np.int64)
    neighbors = adjacency[rows]
    pos = np.searchsorted(rows, neighbors)
    safe = np.minimum(pos, len(rows) - 1)
    ff = np.where((neighbors >= 0) & (rows[safe] == neighbors), safe, -1)
    return ids, local, vertices[ids].astype(np.float64), ff


def _connected_rows(rows, adjacency):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows = np.sort(rows)
    if len(rows) == 1:
        return [rows]
    dst = adjacency[rows].ravel()
    pos = np.searchsorted(rows, dst)
    safe = np.minimum(pos, len(rows) - 1)
    valid = (dst >= 0) & (rows[safe] == dst)
    src = np.repeat(np.arange(len(rows)), adjacency.shape[1])
    graph = coo_matrix((np.ones(int(valid.sum()), np.uint8), (src[valid], safe[valid])),
                       shape=(len(rows), len(rows))).tocsr()
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return [rows]
    order = np.argsort(labels, kind='stable')
    return [np.sort(r) for r in np.split(rows[order], np.cumsum(np.bincount(labels))[:-1])]


def _split_chart(rows, faces, vertices, owners, adjacency):
    """Bisect only a failed chart, keeping all triangles of each polygon together."""
    polys, inv = np.unique(owners[rows], return_inverse=True)
    if len(polys) < 2:
        _fail('Cannot split UV island along source polygon edges')
    centers = np.zeros((len(polys), 3), dtype=np.float64)
    np.add.at(centers, inv, vertices[faces[rows]].mean(axis=1))
    centers /= np.bincount(inv)[:, None]
    axis = int(np.argmax(np.ptp(centers, axis=0)))
    order = np.argsort(centers[:, axis], kind='stable')
    side = np.zeros(len(polys), dtype=bool)
    side[order[len(order)//2:]] = True
    halves = [_connected_rows(rows[side[inv] == value], adjacency) for value in (False, True)]
    children = halves[0] + halves[1]
    # Defensive invariant: no split across an original polygon, even for unusual adjacency.
    if sum(len(np.unique(owners[r])) for r in children) != len(polys):
        _fail('UV island split breaks source polygon connectivity')
    return children


def _flatten_polygon(vertices, faces, ff):
    """Last resort for ONE polygon only. Triangles/quads are unfolded exactly
    (edge lengths and the original computational diagonal are preserved).
    Larger n-gons use a convex boundary if ordinary projection/LSCM failed.
    Never create a UV seam inside the polygon or change the 3D geometry.
    """
    if len(faces) <= 2:
        if len(faces) == 1:
            a, b, c = map(int, faces[0]); remaining = [(c, 1)]
        else:
            a, b = map(int, np.intersect1d(faces[0], faces[1]))
            c = int(np.setdiff1d(faces[0], [a, b])[0])
            d = int(np.setdiff1d(faces[1], [a, b])[0])
            remaining = [(c, 1), (d, -1)]
        edge = vertices[b] - vertices[a]
        length = float(np.linalg.norm(edge))
        if not np.isfinite(length) or length <= 0:
            _fail('Degenerate source polygon edge')
        direction = edge / length
        uv = np.zeros((len(vertices), 2), dtype=np.float64)
        uv[b, 0] = length
        for k, sign in remaining:
            delta = vertices[k] - vertices[a]
            uv[k] = (float(delta @ direction), sign * float(np.linalg.norm(np.cross(direction, delta))))
        return uv
    # A triangulation of one source polygon has no interior vertices. A strictly
    # convex boundary is a valid planar embedding of its non-crossing diagonals.
    fi, ei = np.nonzero(ff < 0)
    a, b = faces[fi, ei], faces[fi, (ei+1)%3]
    if len(a) != len(vertices) or len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        _fail('Cannot find a single n-gon boundary')
    nxt = dict(zip(map(int, a), map(int, b)))
    loop = [int(a[0])]
    while nxt[loop[-1]] != loop[0] and len(loop) < len(a):
        loop.append(nxt[loop[-1]])
    if len(loop) != len(a) or len(set(loop)) != len(a) or nxt[loop[-1]] != loop[0]:
        _fail('Source n-gon has no simple boundary')
    lengths = np.linalg.norm(vertices[np.roll(loop, -1)] - vertices[loop], axis=1)
    perimeter = float(lengths.sum())
    if not np.isfinite(perimeter) or perimeter <= 0:
        _fail('Degenerate source n-gon boundary')
    # A small uniform contribution avoids nearly coincident UV corners.
    weights = .95 * lengths / perimeter + .05 / len(loop)
    angles = 2*np.pi*np.r_[0., np.cumsum(weights[:-1])]
    uv = np.empty((len(vertices), 2), dtype=np.float64)
    uv[loop] = np.stack((np.cos(angles), np.sin(angles)), axis=1) * (perimeter/(2*np.pi))
    return uv


def _parameterize_charts(vertices, faces, owners, adjacency, labels, param):
    """Native PCA/LSCM; refine only unsuccessful charts along polygon edges."""
    import torch
    order = np.argsort(labels, kind='stable')
    queue = list(reversed(np.split(order, np.cumsum(np.bincount(labels))[:-1])))
    boundary = param._uv_boundary_self_intersects
    accepted = []
    subdivisions = flattened = 0
    while queue:
        rows = np.sort(queue.pop())
        ids, local, vv, ff = _chart_geometry(rows, faces, vertices, adjacency)
        uv = param.ortho_project_concat(vv, np.zeros(len(vv), dtype=np.int64), 1)
        rms, mx, _, _ = param.stretch_metrics_concat(vv, uv, local, np.zeros(len(local), dtype=np.int64), 1)
        valid = _valid_chart(uv, local, ff, boundary)
        if not valid or (len(local)>5 and (float(rms[0])>1.5 or float(mx[0])>2.0)):
            # Native LSCM can yield a folded/collapsed island or a singular solve.
            # Numeric failure is recoverable; unexpected API/device errors are not hidden.
            try:
                uv = param.lscm_chart(torch.from_numpy(vv), torch.from_numpy(local),
                                      torch.from_numpy(ff), pin_positions=uv).detach().cpu().numpy()
            except np.linalg.LinAlgError:
                uv = None
            valid = uv is not None and _valid_chart(uv, local, ff, boundary)
        if valid:
            # Validate the actual precision used by the native atlas packer as well.
            uv = (uv - uv.mean(axis=0)).astype(np.float32)
            valid = _valid_chart(uv, local, ff, boundary)
        if not valid:
            if np.unique(owners[rows]).size > 1:
                children = _split_chart(rows, faces, vertices, owners, adjacency)
                queue.extend(reversed(children))
                subdivisions += 1
                continue
            uv = _flatten_polygon(vv, local, ff).astype(np.float32)
            if not _valid_chart(uv, local, ff, boundary):
                _fail('Cannot unwrap source polygon without changing geometry')
            flattened += 1
        a,b,c = uv[local].transpose(1,0,2); d,e=b-a,c-a
        a2 = float(np.abs(d[:,0]*e[:,1]-d[:,1]*e[:,0]).sum()/2)
        a,b,c = vv[local].transpose(1,0,2)
        a3 = float(np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2)
        if not np.isfinite(a3) or a3 <= 0:
            _fail('Degenerate UV island geometry')
        accepted.append((rows, ids, local, uv, a3, a2))
    log.info('UltraTex: polygon-aware UV: %d charts; %d subdivisions; %d single polygons unfolded',
             len(accepted), subdivisions, flattened)
    return accepted


def constrained_pec(vertices, faces, owners, resolution):
    """Native PEC/LSCM/packer with polygon constraints and local recovery.
    Unsupported API or genuinely degenerate geometry remains an explicit error.
    """
    import torch
    import comfy.model_management as mm
    from comfy_extras import nodes_mesh_postprocess as mp
    dev=mm.get_torch_device(); mp._prepare_gpu_mesh_processing(dev,len(faces)*14*1024)
    v=torch.as_tensor(vertices,dtype=torch.float32,device=dev); f=torch.as_tensor(faces,dtype=torch.int64,device=dev)
    v,f,wmap=mp._uv_weld_vertices(v,f,0.0)
    ff=f.detach().cpu().numpy()
    if np.any((ff[:,0]==ff[:,1])|(ff[:,1]==ff[:,2])|(ff[:,2]==ff[:,0])): _fail('Degenerate faces after PEC welding')
    m=mp._uv_mesh.build_mesh(v,f)
    af=m.faces.detach().cpu().numpy(); av=m.vertices.detach().cpu().numpy(); adj=m.face_face.detach().cpu().numpy()
    if not np.array_equal(af,ff): _fail('PEC changed face order')
    raw=mp._uv_seg.cluster_charts_pec(m,max_cost=1.0,progress_callback=lambda *a:None).detach().cpu().numpy()
    labels,cut=polygon_chart_labels(raw,owners,adj,m.face_area.detach().cpu().numpy())
    log.info('UltraTex: polygon-aware PEC, %d polygons constrained',cut)
    charts = _parameterize_charts(av, af, owners, adj, labels, mp._uv_param)
    vo=np.r_[0,np.cumsum([len(c[1]) for c in charts])].astype(np.int64)
    fo=np.r_[0,np.cumsum([len(c[0]) for c in charts])].astype(np.int64)
    uvs=np.concatenate([c[3] for c in charts]); local_faces=np.concatenate([c[2] for c in charts])
    area3=np.array([c[4] for c in charts]); area2=np.array([c[5] for c in charts])
    density=float(resolution)*np.sqrt(.62/max(float(area3.sum()),1e-20))
    px,py,sw,th,sc,chh,aw,ah=mp._uv_pack.pack_bitmap_concat(uvs,vo,local_faces,fo,area3,area2,texels_per_unit=density,padding_texels=4,progress_callback=lambda *a:None)
    u=mp._uv_pack.apply_placements_concat(uvs,vo,px,py,sw,th,sc,chh,aw,ah)
    nf=np.empty_like(af); seen=np.zeros(len(af),dtype=bool)
    for i,(rows,ids,local,_,_,_) in enumerate(charts):
        if np.any(seen[rows]): _fail('Duplicate faces in UV islands')
        nf[rows]=local+vo[i]; seen[rows]=True
    if not seen.all(): _fail('Missing faces in UV islands')
    vm=np.concatenate([c[1] for c in charts]); vm=vm if wmap is None else np.asarray(wmap)[vm]
    u=np.asarray(u,dtype=np.float32); u[:,1]=1-u[:,1]
    return vm,nf,u


def _visualbruno_prep():
    import sys, types
    for m in list(sys.modules.values()):
        if not isinstance(m, types.ModuleType): continue
        d=m.__dict__
        if all(x in d for x in ('run_prep','unwrap_comfy','sanitize_normals','normalize')):
            return m
    _fail('VisualBruno UltraTex not found')


def _with_uv(mesh, vm, faces, uv, normals, source=None):
    import trimesh
    verts=np.asarray(mesh.vertices)[vm]
    normal=normals[vm]
    if source is not None and source.corner_normals is not None:
        authored=source.corner_normals[source.tri_corners].reshape(-1,3)
        lengths=np.linalg.norm(authored,axis=1)
        valid=np.isfinite(authored).all(1)&np.isfinite(lengths)&(lengths>1e-12)
        if valid.any():
            face_vertices=faces.ravel()
            corner=normal[face_vertices].copy()
            corner[valid]=authored[valid]/lengths[valid,None]
            # Split only computational vertices with distinct corner normals;
            # do not change UVs, face order, or the original polygon record.
            key=np.column_stack((face_vertices,corner))
            _, first, inverse=np.unique(key,axis=0,return_index=True,return_inverse=True)
            indices=face_vertices[first]
            verts, uv, normal=verts[indices],uv[indices],corner[first]
            faces=np.asarray(inverse).reshape(faces.shape)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normal,
                          visual=trimesh.visual.TextureVisuals(uv=uv),process=False)


def _check_mapping(vertices, faces, vm, nf):
    if nf.shape!=faces.shape: _fail('UV unwrap changed face count')
    tol=max(float(np.linalg.norm(np.ptp(vertices,axis=0)))*2e-5,1e-9)
    if not np.allclose(vertices[np.asarray(vm)[nf]],vertices[faces],atol=tol,rtol=0):
        _fail('UV unwrap changed face order or mapping')


def _geometry_only(source):
    import io, trimesh
    buf=io.StringIO()
    np.savetxt(buf,source.match_vertices,fmt='v %.17g %.17g %.17g')
    for start,n in zip(source.starts,source.sizes):
        buf.write('f '+' '.join(str(int(i)+1) for i in source.corners[start:start+n])+'\n')
    buf.seek(0)
    mesh=trimesh.load(buf,file_type='obj',force='mesh')
    return trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces)


class SUltraTexMeshAuto:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'mesh_path':('STRING',{'default':'','tooltip':'OBJ / FBX / GLB / PLY / STL. Full path or file in input.'}),
                            'uv_mode':(UV_MODES,{'default':'New UV','tooltip':'New UV: unwrap the mesh. Keep your UV: use your existing layout.'})}}
    RETURN_TYPES=('TRIMESH','*','STRING','STRING','S_POLYGON_SOURCE')
    RETURN_NAMES=('trimesh','uv_mode','name','units','source_topology')
    FUNCTION='load'; CATEGORY='s_tools/UltraTex'
    DESCRIPTION='Load a mesh. Create new UVs or keep yours. Preserves OBJ and FBX polygons.'

    @classmethod
    def IS_CHANGED(cls, mesh_path, uv_mode='New UV'):
        import hashlib
        p=_resolve(mesh_path); h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()

    def load(self, mesh_path, uv_mode='New UV'):
        import trimesh
        path=_resolve(mesh_path); source=source_for(path)
        if uv_mode not in UV_MODES:
            _fail('Select New UV or Keep your UV')
        mode = 'keep_existing' if uv_mode == 'Keep your UV' else 'comfy_gpu'
        try:
            mesh=trimesh.load(_readable(path),force='mesh')
        except Exception:
            if mode == 'keep_existing' or source is None:
                raise
            # New UV needs only the original geometry, even if the old UVs
            # prevented the normal mesh loader from reading the file.
            mesh=_geometry_only(source)
            log.warning('UltraTex: recovered original geometry before new UV')
        if mode=='keep_existing':
            _require_uv(mesh, source)
        elif source is None:
            # VisualBruno unwraps and maps existing vertex normals itself.
            normal=np.asarray(mesh.vertex_normals,dtype=np.float64)
            mesh=trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces,vertex_normals=normal,process=False)
        else:
            mesh=trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces)
        log.info('UltraTex UV: %s',mode)
        if source is None:
            return mesh,mode,_stem(path),_units(path),None
        try:
            bind_triangles(source,mesh.vertices,mesh.faces)
        except ValueError:
            if mode=='keep_existing': raise
            # A partially indexed OBJ can load without an exception but return
            # malformed triangles. Rebuild only the geometry, without any UV indices.
            mesh=_geometry_only(source)
            bind_triangles(source,mesh.vertices,mesh.faces)
            log.warning('UltraTex: recovered original polygon geometry before new UV')
        if mode!='keep_existing':
            prep=_visualbruno_prep(); verts=np.asarray(mesh.vertices,dtype=np.float64); faces=np.asarray(mesh.faces,dtype=np.int64)
            v,_,_=prep.normalize(verts,faces)
            normals=prep.sanitize_normals(v,faces,np.asarray(mesh.vertex_normals,dtype=np.float64))
            # For source polygons use native PEC with polygon constraints from the
            # start: do not build and pack a triangle-only atlas just to discard it.
            def polygon_unwrap():
                try:
                    return constrained_pec(v,faces,source.owner,4096)
                except (ImportError, AttributeError, TypeError) as exc:
                    raise RuntimeError('UltraTex: polygon-aware PEC is unavailable in this ComfyUI version; original topology export stopped.') from exc
            constrained = bool(np.any(source.sizes>3))
            if constrained:
                vm,nf,uv=polygon_unwrap()
            else:
                vm,nf,uv=prep.unwrap_comfy(v,faces,4096,4)
            vm,nf,uv=np.asarray(vm),np.asarray(nf),np.asarray(uv)
            _check_mapping(verts,faces,vm,nf)
            _,split=corner_values(source,uv[nf])
            if np.any(split) and not constrained:
                log.info('UltraTex: UV seam inside source polygon detected; constrained PEC before baking')
                vm,nf,uv=polygon_unwrap()
                _check_mapping(verts,faces,vm,nf)
            mesh=_with_uv(mesh,vm,nf,uv,normals,source)
            _require_uv(mesh)
        _,split=corner_values(source,np.asarray(mesh.visual.uv)[mesh.faces])
        if split.any(): _fail('UV seam inside source polygon; export stopped')
        source.expected_faces=np.asarray(mesh.faces,dtype=np.int64).copy()
        source.expected_uv=np.asarray(mesh.visual.uv,dtype=np.float32).copy()
        source.expected_vertices=np.asarray(mesh.vertices,dtype=np.float64).copy()
        log.info('UltraTex: original topology retained: %d vertices, %d polygons (%d quads)',len(source.vertices),len(source.sizes),int((source.sizes==4).sum()))
        # The UV is already generated or explicitly retained. Prep must not unwrap it again.
        return mesh,'keep_existing',_stem(path),_units(path),source


@dataclass
class PolygonExport:
    vertices: np.ndarray
    corners: np.ndarray
    sizes: np.ndarray
    uvs: np.ndarray
    normals: np.ndarray | None


def export_record(tm, source):
    if source is None: return None
    f=np.asarray(tm.faces,dtype=np.int64); uv=getattr(tm.visual,'uv',None)
    if uv is None or not np.array_equal(f,source.expected_faces) or not np.allclose(uv,source.expected_uv,rtol=0,atol=UV_TOL):
        _fail('UV or face mapping changed after baking; topology export stopped')
    verts=np.asarray(tm.vertices); src=source.expected_vertices
    if verts.shape!=src.shape or not np.allclose(verts,src,rtol=0,atol=max(float(np.linalg.norm(np.ptp(src,axis=0)))*2e-6,1e-8)):
        _fail('Geometry changed after baking; topology export stopped')
    uvs,split=corner_values(source,np.asarray(uv)[f])
    if split.any(): _fail('UV seam inside source polygon; export stopped')
    normal=np.asarray(tm.vertex_normals,dtype=np.float64)
    normals=None
    if normal.shape==(len(verts),3):
        normals=np.zeros((len(source.corners),3),dtype=np.float64); counts=np.zeros(len(source.corners),dtype=np.int64)
        np.add.at(normals,source.tri_corners.ravel(),normal[f].reshape(-1,3)); np.add.at(counts,source.tri_corners.ravel(),1)
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    return PolygonExport(source.vertices.copy(),source.corners.copy(),source.sizes.copy(),uvs,normals)
