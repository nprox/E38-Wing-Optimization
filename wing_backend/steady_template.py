r"""Model: GPT 6.2 Astra Extra High

Prompt
Embed the six UTF-8 SIMPLE dictionaries in source/template from seed-10ms-a1rBRA, keyed by relative path. Preserve the v2412 laminar schemes, coefficients, mesh correction and pressure/velocity relaxation settings. The caller fills case-specific settings and fields.

\begin{response}
"""
TEMPLATE = {
    'system/fvSolution': """FoamFile
{ version 2.0; format ascii; class dictionary; object fvSolution; }

solvers {
    p { solver GAMG; tolerance 1e-7; relTol 0.05; smoother GaussSeidel; }
    pFinal { $p; relTol 0; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }
    UFinal { $U; relTol 0; }
}
SIMPLE { nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
relaxationFactors { fields { p 0.3; } equations { U 0.55; } }
""",
    'system/fvSchemes': """FoamFile
{ version 2.0; format ascii; class dictionary; object fvSchemes; }

ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default Gauss linear; div(phi,U) Gauss upwind; }
laplacianSchemes { default Gauss linear limited 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.33; }
fluxRequired { default no; p; }

""",
    'system/decomposeParDict': """FoamFile
{ version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains 4; method scotch;
""",
    'system/controlDict': """FoamFile
{ version 2.0; format ascii; class dictionary; object controlDict; }
application simpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime 640;
deltaT 1;
writeControl timeStep; writeInterval 640; timePrecision 10;
writeFormat ascii; writePrecision 10; writeCompression off; runTimeModifiable false;
functions {
    wingCoeffs {
        type forceCoeffs; libs ("libforces.so"); patches (wing);
        rho rhoInf; rhoInf 1.225; magUInf 10; lRef 0.22; Aref 0.209;
        CofR (0 0 0); dragDir (0.974993670918 0.222232629623 0); liftDir (-0.222232629623 0.974993670918 0); pitchAxis (0 0 1);
        log false; writeControl timeStep; writeInterval 1;
    }
}
""",
    'constant/transportProperties': """FoamFile
{ version 2.0; format ascii; class dictionary; object transportProperties; }
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] 1.5e-05;
""",
    'constant/turbulenceProperties': """FoamFile
{ version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""",
}
# \end{response}
