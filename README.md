## E38-Wing-Optimization
An experimental application of a modified Twin Delayed Deep Deterministic Policy Gradient (TD3) to parametric airfoil optimization through computational fluid dynamics (CFD / openFOAM).


The objective is to minimize drag with a thresholded lift of 39.24N at 10 m/s.


The actor body concats standard ReLU and thresholded absolute ReLU activations through fully connected layers.
The actor head uses with seven independent instances of AbsSoft: $\text{tanh}(x)\cdot\text{softmax}\left(\frac{|x|}{w}\right)$; with parameter w>0 instantiated at $\sqrt{n}$.
The heads adjust the airfoil, chord, curvature, thickness, local incidence, angle of attack, and projected half-span. 


Twin critics evaluate the expected improvement in the objective function.
Wing geometries are meshed through Gmsh and evaluated using OpenFOAM.


### Repository
- TD3.py: Actor, critics, custom activation layers, and model updates.
- train.py: Training, evaluation, and parallel simulation management.
- environment.py: State transitions, geometric constraints, and simulation interface.
- wing_mesher.py: Parametric wing surface generation.
- wing_score.py: Objective function.
- replay.py: Parent selection, exploration, and experience replay.
- checkpoint.py: Model and optimizer storage through SafeTensors.
- wing_backend/: Mesh generation, OpenFOAM configuration, execution, and convergence checks.
- data/: Archived geometries and simulation results from previous experiments.


Requires Linux, Python, PyTorch, NumPy, SafeTensors, Gmsh, OpenFOAM, and MPI.


Initialize to OpenFOAM environment:

```bash
source /usr/lib/openfoam/openfoam2412/etc/bashrc
```


Train using previously evaluated wing geometries with four concurrent simulations and four MPI ranks per simulation:

```bash
python3 train.py start wing01 \
    --design recent \
    --workers 4 \
    --ranks 4 \
    --forever
```


Check progress:

```bash
python3 train.py status wing01
```

Resume training:

```bash
python3 train.py resume wing01
```

Evaluate a saved geometry:

```bash
python3 train.py evaluate test01 \
    --design TD3_18308 \
    --speed 10 \
    --ranks 4
```

Training checkpoints, model weights, and simulation results are stored in `../runs/` under the run name in the repo's parent folder.
