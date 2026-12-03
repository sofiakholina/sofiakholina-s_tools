"""FBX/OBJ polygon output with independent position, UV and normal indexing."""
import os
import numpy as np
from . import textured_writers as TW


def write_polygon(path,name,vertices,corners,sizes,normals,uvs,png_name,unit_cm=100.0):
    vertices=np.asarray(vertices,dtype=np.float64)
    corners=np.asarray(corners,dtype=np.int64).ravel(); sizes=np.asarray(sizes,dtype=np.int64)
    uvs=np.asarray(uvs,dtype=np.float64)
    if np.any(sizes<3) or sizes.sum()!=len(corners) or uvs.shape!=(len(corners),2) or not np.isfinite(uvs).all() or np.any(corners<0) or np.any(corners>=len(vertices)):
        raise ValueError('Save 3D: invalid source polygon topology or UV.')
    if normals is not None and (np.asarray(normals).shape!=(len(corners),3) or not np.isfinite(normals).all()):
        raise ValueError('Save 3D: invalid polygon normals.')
    if os.path.splitext(path)[1].lower()=='.fbx':
        return TW.write_fbx(path,name,vertices,corners,normals,uvs,png_name,unit_cm=unit_cm,polygon_sizes=sizes)
    mtl=os.path.splitext(os.path.basename(path))[0]+'.mtl'
    # Positions deliberately not welded: vertex identity is part of topology.
    tex,ti=TW._weld(uvs.astype(np.float32))
    if normals is not None: nrm,ni=TW._weld(np.asarray(normals,dtype=np.float32))
    with open(path,'w',encoding='utf-8',newline='\n') as f:
        f.write(f'# s_tools: original polygon topology\nmtllib {mtl}\no {name}\n')
        np.savetxt(f,vertices,fmt='v %.17g %.17g %.17g')
        np.savetxt(f,tex,fmt='vt %.9g %.9g')
        if normals is not None: np.savetxt(f,nrm,fmt='vn %.9g %.9g %.9g')
        f.write(f'usemtl {name}_mat\ns 1\n')
        p=0
        for size in sizes:
            end=p+int(size)
            if normals is None: face=' '.join(f'{corners[j]+1}/{ti[j]+1}' for j in range(p,end))
            else: face=' '.join(f'{corners[j]+1}/{ti[j]+1}/{ni[j]+1}' for j in range(p,end))
            f.write('f '+face+'\n');p=end
    with open(os.path.join(os.path.dirname(path),mtl),'w',encoding='utf-8',newline='\n') as f:
        f.write(f'newmtl {name}_mat\nKa 0 0 0\nKd 1 1 1\nKs 0 0 0\nNs 0\nd 1\nillum 1\nmap_Kd {png_name}\n')
