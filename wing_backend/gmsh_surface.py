r"""Model: GPT 6.2 Astra Extra High

Prompt
Adapt Geometry and the farfield box from the 10 m/s collector mesh_helpers.py. Accept CFD-axis rings (L,R,3) and supplied ring-index triangles. Keep all wetted triangles including the complete tip; remove root cap triangles, use the closed root ring as a hole in the root symmetry plane. Match seed HXT/MSH2 size settings and physical patch names. Do not rebuild or interpolate the wing.

\begin{response}
"""
class Geometry:
    def __init__(self):self.lines={};self.cmd=[];self.loop_count=0;self.face_count=0
    def __add__(self,value):self.cmd.append(value);return self
    def point(self,i,pos,size):
        self.cmd.append(f'Point({i})={{{pos[0]:.12g},{pos[1]:.12g},{pos[2]:.12g},{size}}};')
    def edge(self,a,b):
        rev=a>b
        key=(b,a) if rev else (a,b)
        if key not in self.lines:
            idx=len(self.lines)+1;self.lines[key]=idx
            self.cmd.append(f'Line({idx})={{{key[0]},{key[1]}}};')
        return -self.lines[key] if rev else self.lines[key]
    def loop(self,points):
        edges=[self.edge(a,b) for a,b in zip(points,points[1:]+points[:1])]
        self.loop_count+=1
        self.cmd.append(f'Curve Loop({self.loop_count})={{{",".join(map(str,edges))}}};')
        return self.loop_count
    def face(self,points,holes=()):
        loops=[self.loop(points),*map(self.loop,holes)]
        self.face_count+=1
        self.cmd.append(f'Plane Surface({self.face_count})={{{",".join(map(str,loops))}}};')
        return self.face_count

def solid_geo(rings,faces,chord,span,fine,far=.45):
    geo=Geometry()
    geo+='Mesh.MshFileVersion=2.2; Mesh.Algorithm=6; Mesh.Algorithm3D=10; Mesh.Optimize=1;'
    geo+=f'Mesh.MeshSizeMin={fine/3}; Mesh.MeshSizeMax={far};'
    # Tight trailing-edge spacing on angular Lobatto rings requires distinct CAD points.
    geo+='Geometry.Tolerance=1e-12;'
    n,m,_=rings.shape
    for i,pt in enumerate(rings.reshape(-1,3),1):
        geo.point(i,pt,fine)
    wing=[geo.face([int(i)+1 for i in tri]) for tri in faces if not (tri<m).all()]
    radius=12*chord
    cap=span/2+8*chord
    v=list(range(n*m+1,n*m+9))
    for i,pt in zip(v,[(x,y,z) for z in (0,cap) for x,y in [(-radius,-radius),(radius,-radius),(radius,radius),(-radius,radius)]]):
        geo.point(i,pt,far)
    face=lambda indices:geo.face([v[k] for k in indices])
    groups={'wing':wing,'left':[face([0,4,7,3])],'right':[face([1,2,6,5])],
            'bottom':[face([0,1,5,4])],'top':[face([3,7,6,2])],'outerSpan':[face([4,5,6,7])],
            'root':[geo.face(v[:4][::-1],[list(range(1,m+1))])]}
    ids=','.join(str(f) for surfaces in groups.values() for f in surfaces)
    geo+=f'Surface Loop(1)={{{ids}}}; Volume(1)={{1}}; Physical Volume("fluid")={{1}};'
    for name,surfaces in groups.items():
        geo+=f'Physical Surface("{name}")={{{",".join(map(str,surfaces))}}};'
    return '\n'.join(geo.cmd)+'\n'
# \end{response}
