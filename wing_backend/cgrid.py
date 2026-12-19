r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce the original 2D C-grid construction from the supplied archive. Support a supplied cyclic profile, enforce positive cells and paired faces, and emit the five OpenFOAM polyMesh lists. Preserve constants, signatures, and numerical behavior of general/wingtd3/cgrid.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""Body-fitted 2D C-grid. Metres in polyMesh, dimensionless chord in construction."""
import math
from collections import defaultdict

PRESETS={"coarse":(96,40,20,40),"medium":(160,64,28,56),"fine":(240,96,40,80)}

def header(name,kind,location):
    return f'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {kind};\n    location "{location}";\n    object {name};\n}}\n'

def vec(values):
    return '('+' '.join(f'{v:.14g}' for v in values)+')'

def graded(n,first):
    """Fractions of length, with a geometric progression and the requested first cell."""
    if not 0<first<1: raise ValueError("First cell must be smaller than its band.")
    lo,hi=0.0,2.0
    def total(r):
        return sum(r**i for i in range(n))*first
    while total(hi)<1: hi*=2
    for _ in range(54):
        mid=(lo+hi)/2
        if total(mid)>1: hi=mid
        else: lo=mid
    sizes=[first*((lo+hi)/2)**i for i in range(n)]
    edges=[0.]
    for size in sizes: edges.append(edges[-1]+size)
    edges[-1]=1.
    return edges

def profile(cfg,n):
    if "profile_xy" in cfg:
        ring=cfg["profile_xy"]
        return ring+[ring[0]]
    radii=cfg.get("p")
    if radii is None:
        points=[]
        for i in range(n+1):
            x=(1+math.cos(math.tau*i/n))/2
            y=.6*(.2969*math.sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4)
            points.append((x,0. if i in (0,n//2,n) else (y if i<n//2 else -y)))
        return points
    m=len(radii)
    if m<8 or m%2 or any(not math.isfinite(r) or r<=0 for r in radii):
        raise ValueError("p must contain an even number (>= 8) of positive finite radii in metres.")
    c=cfg["chord"]
    if any(abs(radii[i]-c/2)>1e-7*c for i in (0,m//2)):
        raise ValueError("Leading and trailing radii must equal half the chord.")
    verts=[(.5+r/c*math.cos(math.tau*i/m),r/c*math.sin(math.tau*i/m)) for i,r in enumerate(radii)]
    verts[0]=(1.,0.); verts[m//2]=(0.,0.)
    if any(not -1e-9<=x<=1+1e-9 for x,_ in verts):
        raise ValueError("The proposed shape extends beyond the fixed chord.")
    verts.append(verts[0])
    # Preserve every design vertex, including sharp ones; distribute extra panels by length.
    out=[]
    for half in (verts[:m//2+1],verts[m//2:]):
        lengths=[math.dist(a,b) for a,b in zip(half,half[1:])]
        counts=[1]*len(lengths)
        for _ in range(max(n//2,len(lengths))-len(lengths)):
            j=max(range(len(lengths)),key=lambda i:lengths[i]/counts[i])
            counts[j]+=1
        for a,b,count in zip(half,half[1:],counts):
            out.extend(tuple(x+(y-x)*i/count for x,y in zip(a,b)) for i in range(count))
    return out+[out[0]]

def mesh(case,cfg):
    n,nw,nbl,nout=PRESETS[cfg["mesh"]]
    foil=profile(cfg,n); n=len(foil)-1
    c,depth=cfg["chord"],cfg["depth"]
    up,down,height=(cfg[k] for k in ("up","down","height"))
    wake=[down*z+1 for z in graded(nw,.003/down)]
    columns=[]
    for x in reversed(wake[1:]): columns.append(((x,0.),(0.,1.),(x,height)))
    for i,(x,y) in enumerate(foil):
        if i in (0,n):
            nx,ny=0.,(1. if i==0 else -1.)
        else:
            ax,ay=foil[i-1]; bx,by=foil[i+1]
            nx,ny=by-ay,ax-bx
            if x>.72: nx*=max(0.,(1.-x)/.28)
            norm=math.hypot(nx,ny)
            if norm<1e-12: raise ValueError("Degenerate section tangent.")
            nx,ny=nx/norm,ny/norm
        theta=math.pi*i/n
        columns.append(((x,y),(nx,ny),(1-(1+up)*math.sin(theta),height*math.cos(theta))))
    for x in wake[1:]: columns.append(((x,0.),(0.,-1.),(x,-height)))
    nr=nbl+nout
    # Wall band thickness 4% chord. Refine first height with each preset.
    first={"coarse":2.4e-4,"medium":1.3e-4,"fine":7e-5}[cfg["mesh"]]
    band=.04
    inside=graded(nbl,first/band)
    last=band*(1.-inside[-2])
    xy=[]; ids={}; grid=[]
    for (x,y),(nx,ny),(fx,fy) in columns:
        # Open the wake band downstream as streamwise cells stretch. Wall spacing
        # is unchanged along the foil and the two wake faces still meet exactly.
        expansion=1+min(32.,1.5*max(0.,x-1))
        width=band*expansion
        mx,my=x+width*nx,y+width*ny
        length=math.hypot(fx-mx,fy-my)
        coords=[(x+width*t*nx,y+width*t*ny) for t in inside]
        coords += [(mx+t*(fx-mx),my+t*(fy-my)) for t in graded(nout,last*expansion/length)[1:]]
        row=[]
        for xx,yy in coords:
            key=(round(xx*c,13),round(yy*c,13))
            if key not in ids: ids[key]=len(xy); xy.append(key)
            row.append(ids[key])
        grid.append(row)
    np=len(xy); quads=[]; owners={}; boundary=defaultdict(list); inner=[]
    for i in range(len(grid)-1):
        for j in range(nr):
            q=(grid[i][j],grid[i][j+1],grid[i+1][j+1],grid[i+1][j])
            for k in range(4):
                (x,y),(u,v),(w,z)=(xy[q[(k+t)%4]] for t in range(3))
                if (u-x)*(z-y)-(v-y)*(w-x)<=0:
                    raise ValueError(f"Folded cell at C-grid column {i}, layer {j}; reduce shape edit.")
            cell=len(quads); quads.append(q)
            boundary["frontAndBack"].extend([(cell,q[::-1]),(cell,tuple(v+np for v in q))])
            for k,(a,b) in enumerate(zip(q,q[1:]+q[:1])):
                patch=None
                if (i==0 and k==0) or (i==len(grid)-2 and k==2): patch="outlet"
                if j==nr-1 and k==1: patch="farfield"
                if j==0 and k==3 and nw<=i<nw+n: patch="foil"
                f=(a,b,b+np,a+np)
                if patch: boundary[patch].append((cell,f));continue
                key=tuple(sorted((a,b)))
                if key in owners:
                    owner,face=owners.pop(key)
                    if face[0]!=b: raise ValueError("Face orientation mismatch.")
                    inner.append((owner,cell,face))
                else: owners[key]=(cell,f)
    if owners: raise ValueError("Unpaired internal faces, including wake seam.")
    inner.sort(key=lambda f:(f[0],f[1]))
    faces=[f for _,_,f in inner]; owner=[a for a,_,_ in inner]; neighbour=[b for _,b,_ in inner]
    patches=[]
    for name in ("foil","farfield","outlet","frontAndBack"):
        rows=boundary[name]; typ={"foil":"wall","frontAndBack":"empty"}.get(name,"patch")
        patches.append(f"{name}\n{{ type {typ}; nFaces {len(rows)}; startFace {len(faces)}; }}")
        for a,f in rows: faces.append(f);owner.append(a)
    path=case/"constant"/"polyMesh";path.mkdir(parents=True)
    def write(name,kind,size,data):
        with (path/name).open("w") as f:
            f.write(header(name,kind,"constant/polyMesh")+str(size)+"\n(\n")
            for row in data:f.write(row+"\n")
            f.write(")\n")
    write("points","vectorField",2*np,(vec((x,y,z)) for z in (0.,depth) for x,y in xy))
    write("faces","faceList",len(faces),("4("+" ".join(map(str,f))+")" for f in faces))
    write("owner","labelList",len(owner),map(str,owner));write("neighbour","labelList",len(neighbour),map(str,neighbour))
    write("boundary","polyBoundaryMesh",len(patches),patches)
    return dict(cells=len(quads),surface_faces=n,wake_cells_each_side=nw,wall_normal_cells=nr,
                first_layer_m=c*first,domain_x_m=[-up*c,(1+down)*c],domain_y_m=[-height*c,height*c])
# \end{response}
