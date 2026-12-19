r"""Model: GPT 6.2 Astra Extra High

Prompt
Reproduce the 2D foil/farfield/outlet/frontAndBack dictionaries, force coefficients and time controls from the attached project source. Preserve constants, signatures, and numerical behavior of general/wingtd3/section_dicts.py in TD3_Wing_Source_and_Trial_Examples.zip. Keep original computational code below this attribution.

\begin{response}
"""
"""2D OpenCFD dictionaries from the saved airfoil C-grid case."""
import math
from pathlib import Path
from .cgrid import header,vec
def emit(case,name,body,kind="dictionary"):
    p=case/name;p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(header(p.name,kind,str(Path(name).parent))+body.strip()+"\n")

def configure(case,c):
    speed=c["speed"];angle=math.radians(c["alpha"]);co,si=math.cos(angle),math.sin(angle)
    U=vec((speed*co,speed*si,0));steady=c["solver"]=="simple";rans=c["model"]!="laminar"
    tu=c["tu"];k=1.5*(speed*tu/100)**2;omega=math.sqrt(k)/(.09**.25*c["length"])
    retheta=1173.51-589.428*tu+.2196/tu**2 if tu<=1.3 else 331.5/(tu-.5658)**.671
    fixed=lambda v:f"type fixedValue; value uniform {v};"
    zero="type zeroGradient;"
    def field(name,kind,dim,val,wall,far,out):
        patches={"foil":wall,"farfield":far,"outlet":out,"frontAndBack":"type empty;"}
        body=f"dimensions [{dim}];\ninternalField uniform {val};\nboundaryField\n{{\n"
        emit(case,"0/"+name,body+"".join(f"    {n} {{ {v} }}\n" for n,v in patches.items())+"}",kind)
    def outlet(v):return f"type inletOutlet; inletValue uniform {v}; value uniform {v};"
    field("U","volVectorField","0 1 -1 0 0 0 0",U,"type noSlip;",fixed(U),outlet(U))
    field("p","volScalarField","0 2 -2 0 0 0 0","0",zero,zero,fixed(0))
    if rans:
        scalar={"k":("0 2 -2 0 0 0 0",k,fixed(0)),"omega":("0 0 -1 0 0 0 0",omega,
                f"type omegaWallFunction; value uniform {omega:.12g};")}
        if c["model"]=="transition":
            scalar.update(gammaInt=("0 0 0 0 0 0 0",1.,zero),ReThetat=("0 0 0 0 0 0 0",retheta,zero))
        for n,(dim,val,wall) in scalar.items():
            v=f"{val:.12g}";field(n,"volScalarField",dim,v,wall,fixed(v),outlet(v))
        calc="type calculated; value uniform 0;"
        field("nut","volScalarField","0 2 -1 0 0 0 0","0","type nutLowReWallFunction; value uniform 0;",calc,calc)
    emit(case,"constant/transportProperties",f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {c['nu']};")
    model={"transition":"kOmegaSSTLM","sst":"kOmegaSST"}.get(c["model"])
    emit(case,"constant/turbulenceProperties",f"simulationType RAS;\nRAS {{ RASModel {model}; turbulence on; printCoeffs on; }}" if rans else "simulationType laminar;")
    chordtime=c["chord"]/speed
    end=c["iterations"] if steady else c["passages"]*chordtime
    app="simpleFoam" if steady else "pimpleFoam"
    freq=max(1,end//8) if steady else end/8
    dt="deltaT 1;\nwriteControl timeStep;" if steady else (f"deltaT {chordtime/4000:.12g}; adjustTimeStep yes; "
         f"maxCo {c['max_co']}; maxDeltaT {chordtime/80:.12g};\nwriteControl adjustableRunTime;")
    libs='libs ("libOGL.so");' if c["backend"]=="ginkgo" else ""
    plus='yPlus { type yPlus; libs ("libfieldFunctionObjects.so"); useWallFunction false; executeControl writeTime; writeControl writeTime; }' if rans else ""
    emit(case,"system/controlDict",f"""
application {app}; startFrom startTime; startTime 0; stopAt endTime; endTime {end:.12g};
{dt}
writeInterval {freq:.12g}; writeFormat ascii; writePrecision 12; writeCompression off;
timeFormat general; timePrecision 12; runTimeModifiable true;
{libs}
functions
{{
    wingCoeffs
    {{
        type forceCoeffs; libs ("libforces.so"); patches (foil);
        p p; U U; rho rhoInf; rhoInf {c['rho']}; magUInf {speed}; lRef {c['chord']}; Aref {c['chord']*c['depth']:.12g};
        CofR {vec((c['chord']/4,0,0))}; dragDir {vec((co,si,0))}; liftDir {vec((-si,co,0))}; pitchAxis (0 0 1);
        writeControl timeStep; writeInterval 1; log false;
    }}
    {plus}
}}""")
    time_scheme="steadyState" if steady else "backward"
    bound="bounded " if steady else ""
    adv=f"{bound}Gauss limitedLinear 1";vadv=f"{bound}Gauss linearUpwind grad(U)"
    emit(case,"system/fvSchemes",f"""
ddtSchemes {{ default {time_scheme}; }}
gradSchemes {{ default Gauss linear; grad(U) cellLimited Gauss linear 1; }}
divSchemes {{
    default none; div(phi,U) {vadv}; div(phi,k) {adv}; div(phi,omega) {adv};
    div(phi,gammaInt) {adv}; div(phi,ReThetat) {adv};
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear limited 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited 0.5; }}
wallDist {{ method meshWave; }}
fluxRequired {{ default no; p; }}
""")
    pressure="solver GAMG; smoother GaussSeidel;"
    if c["backend"]=="ginkgo":
        pressure="solver GKOCG; executor cuda; preconditioner BJ; updateInitGuess true; scaling -1; maxIter 1000;"
    loop=("SIMPLE { nNonOrthogonalCorrectors 1; }\nrelaxationFactors { fields { p 0.3; } equations { \".*\" 0.7; } }"
          if steady else "PIMPLE { momentumPredictor yes; nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 1; }\nrelaxationFactors { equations { \".*\" 1; } }")
    emit(case,"system/fvSolution",f"""
solvers {{
    p {{ {pressure} tolerance 1e-7; relTol 0.02; }}
    pFinal {{ $p; relTol 0; }}
    "(U|k|omega|gammaInt|ReThetat)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
    "(U|k|omega|gammaInt|ReThetat)Final" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }}
}}
{loop}
""")
    emit(case,"system/mapFieldsDict","patchMap ();\ncuttingPatches ();")
    return {"application":app,"end":end,"Re":speed*c["chord"]/c["nu"],"inlet_velocity":U,"kIn":k,"omegaIn":omega,"ReThetatIn":retheta}
# \end{response}
