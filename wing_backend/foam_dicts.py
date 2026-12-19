r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce the existing OpenCFD fields, transient 3D dictionaries and header-based final-quarter time-weighted coefficient integration. Preserve constants, signatures, and numerical behavior of general/wingtd3/foam_dicts.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""Case dictionaries and coefficient integration from the saved wing_foam.py."""
import bisect,math
from pathlib import Path
RHO,NU=1.225,1.5e-5
def vector(values):
    return "(" + " ".join(f"{v:.12g}" for v in values) + ")"


def foam_file(case, name, body, kind="dictionary"):
    path = case / name
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"FoamFile\n{{ version 2.0; format ascii; class {kind}; object {path.name}; }}\n"
    path.write_text(header + body + "\n", encoding="ascii")


def fields(case, mode, ux, uy):
    velocity = vector((ux,uy,0))
    ub, pb = {"wing":"type fixedValue; value uniform (0 0 0);"}, {"wing":"type zeroGradient;"}
    for name,normal in (("left",(-1,0)),("right",(1,0)),("bottom",(0,-1)),("top",(0,1))):
        flux = normal[0]*ux+normal[1]*uy
        fixed = f"type fixedValue; value uniform {velocity};"
        if abs(flux) < 1e-10:
            ub[name],pb[name] = "type slip;", "type zeroGradient;"
        elif flux < 0:
            ub[name],pb[name] = fixed,"type zeroGradient;"
        else:
            ub[name] = f"type inletOutlet; inletValue uniform {velocity}; value uniform {velocity};"
            pb[name] = "type fixedValue; value uniform 0;"
    for name in (["emptySides"] if mode=="2d" else ["root","outerSpan"]):
        ub[name] = pb[name] = "type empty;" if mode=="2d" else "type symmetryPlane;"
    for key,dim,initial,bcs,kind in (("U","0 1 -1 0 0 0 0",velocity,ub,"volVectorField"),
                                    ("p","0 2 -2 0 0 0 0","0",pb,"volScalarField")):
        body = "\n".join(f"  {k} {{ {v} }}" for k,v in bcs.items())
        foam_file(case,"0/"+key,f"dimensions [{dim}];\ninternalField uniform {initial};\nboundaryField\n{{\n{body}\n}}",kind)


def dictionaries(case, solver, chord, area, speed, alpha, duration):
    a = math.radians(alpha)
    co,si = math.cos(a),math.sin(a)
    modular = solver=="foamRun"
    props = f"nu [0 2 -1 0 0 0 0] {NU};"
    if modular:
        foam_file(case,"constant/physicalProperties","viscosityModel constant;\n"+props)
        foam_file(case,"constant/momentumTransport","simulationType laminar;")
    else:
        foam_file(case,"constant/transportProperties","transportModel Newtonian;\n"+props)
        foam_file(case,"constant/turbulenceProperties","simulationType laminar;")
    end = duration*chord/speed
    control = f"""application {solver};
startFrom startTime; startTime 0; stopAt endTime; endTime {end:.12g};
deltaT {min(end/30,chord/speed/1000):.12g}; adjustTimeStep yes; maxCo 0.7; maxDeltaT {chord/speed/15:.12g};
writeControl adjustableRunTime; writeInterval {end:.12g}; timePrecision 12;
writeFormat ascii; writePrecision 10; writeCompression off; runTimeModifiable false;
functions {{
    wingCoeffs {{
        type forceCoeffs; libs ("libforces.so"); patches (wing);
        rho rhoInf; rhoInf {RHO}; magUInf {speed:.12g}; lRef {chord:.12g}; Aref {area:.12g};
        CofR (0 0 0); dragDir {vector((co,si,0))}; liftDir {vector((-si,co,0))}; pitchAxis (0 0 1);
        log false; writeControl timeStep; writeInterval 1;
    }}
}}"""
    if modular:
        control += "\nsolver incompressibleFluid;"
    foam_file(case,"system/controlDict",control)
    foam_file(case,"system/fvSchemes","""
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default Gauss linear; div(phi,U) Gauss limitedLinearV 1; }
laplacianSchemes { default Gauss linear limited 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
fluxRequired { default no; p; }
""")
    foam_file(case,"system/fvSolution","""
solvers {
    p { solver GAMG; tolerance 1e-7; relTol 0.05; smoother GaussSeidel; }
    pFinal { $p; relTol 0; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }
    UFinal { $U; relTol 0; }
}
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
""")
    return end


def coefficients(case, end):
    paths = [p for p in (case/"postProcessing/wingCoeffs").glob("*/*.dat") if "coeff" in p.name.lower()]
    if len(paths)!=1:
        raise RuntimeError(f"Expected one force coefficient history in {case}/postProcessing/wingCoeffs")
    rows, columns = [], None
    for line in paths[0].read_text().splitlines():
        if line.lstrip().startswith("#"):
            keys = line.lstrip()[1:].lower().split()
            if {"time","cl","cd"} <= set(keys):
                columns = [keys.index(k) for k in ("time","cl","cd")]
        elif columns and line.strip():
            data = line.split()
            rows.append(tuple(float(data[k]) for k in columns))
    if len(rows)<2 or any(not math.isfinite(x) for row in rows for x in row):
        raise RuntimeError(f"Missing or invalid force data in {paths[0]}")
    times = [r[0] for r in rows]
    start = 0.75*end
    if any(b<=a for a,b in zip(times,times[1:])) or times[0]>start or not math.isclose(times[-1],end,rel_tol=2e-6):
        raise RuntimeError(f"Force history does not span the final quarter of the run: {paths[0]}")
    k = max(0,bisect.bisect_right(times,start)-1)
    f = (start-times[k])/(times[k+1]-times[k])
    first = (start,*(rows[k][j]+f*(rows[k+1][j]-rows[k][j]) for j in (1,2)))
    tail = [first]+rows[k+1:]
    means = [sum((b[0]-a[0])*(a[j]+b[j])/2 for a,b in zip(tail,tail[1:]))/(times[-1]-start) for j in (1,2)]
    return means, str(paths[0].relative_to(case))
# \end{response}
