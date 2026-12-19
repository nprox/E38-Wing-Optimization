r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce the structured 3D near-wing cell shift. Rotate points about interpolated station pivots, fade outside the near-wing band and beyond the tip, then replace the points file. Preserve constants, signatures, and numerical behavior of general/wingtd3/rotate_grid.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""Rotate each near-wing cross-section and smoothly anchor the exterior boundaries."""
import io
import numpy as np

def rotate_grid(case,reference,pivots,angles,chord):
    path=case/'constant/polyMesh/points'
    text=path.read_text()
    start=text.index('\n(\n')+3;end=text.index('\n)',start)
    flat=np.fromstring(text[start:end].replace('(','').replace(')',''),sep=' ')
    points=flat.reshape(-1,3);z=points[:,2];stations=reference[:,0,2]
    p=np.column_stack([np.interp(z,stations,column) for column in pivots.T])
    local=points[:,:2]-p
    radius=np.linalg.norm(local,axis=1)
    # Include the entire section even if the learned pivot lies ahead of the leading edge.
    extent=np.max(np.linalg.norm(reference[:,:,:2]-pivots[:,None],axis=2),axis=1)
    inner=np.maximum((.24/.22)*chord,np.interp(z,stations,extent)+.01*chord)
    outer=inner+(.66/.22)*chord
    def fade(t):
        t=np.clip(t,0,1)
        return 1-t*t*(3-2*t)
    spin=np.interp(z,stations,angles)*fade((radius-inner)/(outer-inner))*fade((z-stations[-1])/(8*chord))
    c,s=np.cos(spin),np.sin(spin)
    points[:,:2]=p+np.column_stack((c*local[:,0]-s*local[:,1],s*local[:,0]+c*local[:,1]))
    buf=io.StringIO();np.savetxt(buf,points,fmt='(%.12g %.12g %.12g)')
    tmp=path.with_suffix('.tmp');tmp.write_text(text[:start]+buf.getvalue().rstrip('\n')+text[end:])
    tmp.replace(path)
# \end{response}
