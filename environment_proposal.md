> Historical notes for the original 151-coordinate adapter. See [README.md](README.md) for the current 152-coordinate trainer.

# Wing TD3 environment — proposed author/reviewer split

The bundle contains `environment.py` and the `wing_backend/` package. The adapter decodes the proposed 151-value physical state, calls your existing mesher and runs a steady 3D CFD case. Your part of the environment is `state_advance`, reset, step, masks, reward and episode boundaries. The trainer owns replay sampling, exploration, target networks, optimizers, worker scheduling and checkpoints.

## Quick start

Extract the archive beside your mesher. Source your OpenCFD v2412 environment and make PyTorch, NumPy, Gmsh and MPI available. With your current `mesher` function and a physical state tensor `g` of shape `(151,)`, this launches one 10 m/s case:

```python
from environment import evaluate_state

result=evaluate_state("cases",g,mesher)
print(result["lift_n"],result["drag_n"],result["case"])
```

The function accepts your mesher as a callable so you can use your own module name. Inside that mesher, use the matching query grid and total tilt:

```python
theta=2*torch.pi*torch.arange(R,device=r.device,dtype=r.dtype)/R
tip_extension=(-below_top[:,-1,:]*s_t[:,-1,:]).amax(dim=-1)
```

For batch geometry or gradient calculations, call `vertices,faces,half_area,alpha=decode_state(g,mesher)` after importing `decode_state` from `environment`. At the defaults the vertices have shape `(B,3750,3)`, and `faces` is the shared triangle table. CFD runs take one wing per case.

## What is already supplied

| Project source inspected | Responsibility in the rebuild |
|---|---|
| `collect.py`, `source/mesh_helpers.py`, `source/template` | The steady 10 m/s collector was the direct reference for the Gmsh HXT box, boundary patches, grid retries, SIMPLE dictionaries, MPI decomposition, force histories, acceptance tests and full-wing force scaling. The backend accepts your finished triangle mesh. |
| `geometry.py`, `openfoam.py`, `rotate_grid.py`, `foam_dicts.py` | The general 3D route used a structured external volume, a near-wing rotation for straight wings with local twist, and transient PIMPLE. The backend contains the volume-grid and solver operations. The old surface decoder is superseded by your mesher. |
| `cgrid.py`, `section_dicts.py` | The 2D route takes a section outline, builds a one-cell-deep C-grid with an empty front/back pair, and runs PIMPLE. Section loads use the supplied extrusion depth. |
| `solve_clock.py`, `progress.py` | Physical solver deadlines, optional pool timing, and PIMPLE progress forecasts belong to the backend. A shared clock only coordinates callers sharing the same instance in memory. |
| `environment.py`, `parameters.py`, `angle_step.py` | Use as references for the author-owned episode rules, masks, feasible action budgets, station-to-station limits and geometry validation below. Their packed layout differs from the six-head actor. |
| `work_queue.py`, `recovery.py`, `legacy_queue.py`, `general/train.py` | The old coordinator reserved jobs, saved pending requests, committed finished transitions once, and recovered slots. Queue/restart machinery belongs with training and can be delegated. Review the reset distribution and the policy for rejected or missing measurements. Legacy recovery code assumes the old state decoder. |
| `refinement/evaluate.py`, `refinement/schedule.py` | The S1223 study optimized a restricted five-control family; its evaluator added a transient validation run for selected finalists. Preserve that distinction when using its rows alongside seed trials. |

## 1. Decide the state and action contract

A proposed physical state uses the existing 151-value order for easy inspection. Indices below are Python half-open slices. Define units and the grid convention together with the state.

| Actor head | Physical state in proposed geometry vector | Update to review |
|---|---|---|
| `theta_abs` (1) | `150:151` global incidence in radians | Sets the inlet angle. Apply once in CFD. |
| `theta_local` (24) | `125:150` stationwise local incidence in radians | Keep root incidence zero; update stations 1–24. Pass negative local incidence to the mesher with the current sign convention. |
| `l` (24) | `50:75` chord divided by root chord | Root stays at 1. Apply increments to the 24 non-root chord values. |
| `phi_tip` (1) | last element of `75:100` | Relative tip tilt in radians, stored separately through upsampling. |
| `phi_local` (24) | first 24 elements of `75:100` | In the archived 25-slot bend vector these are one fixed root and 23 interior increments. Proposed mapping masks the first actor entry and uses the other 23. Confirm this: 24 *free* local bends plus a fixed root and a separate tip would require a different decoder. |
| `r` (50) | `0:50` dimensionless radial amplitudes | Proposed new convention: store 50 unique controls in descending angular Lobatto order, append the first value for 51 closed interpolation nodes. Carry the grid convention in every stored trial. |
| No head | `100:125` spanwise thickness multipliers | Keep the current state's thickness profile. This preserves differing seed profiles. A trainable thickness head would change the current action layout. |

A 151-value *geometry* and a 124-value *action* have different orders and meanings. Use `actor.unpack_action(a)` before applying the action. If masks, flow or remaining horizon vary across otherwise identical states, include them in the actor/critic observation and set `n_state` accordingly. Keep geometry packing independent of observation packing.

**Decoder conventions.** Chord, thickness and local incidence occupy 25 closed Lobatto nodes on normalized span and are queried at 50 uniformly spaced stations. The adapter cumulatively sums the first 24 bend slots, including the pinned zero, then evaluates those directions from 24 Lobatto nodes at 49 uniform panel locations. It appends the independent tip scalar. For radius, it closes the 50 descending angular controls by repeating the seam value at the 51st node, then applies barycentric interpolation at 75 uniformly spaced ascending angles on `[0,2π)`. The global incidence is passed to the inlet in radians. Only the negative local incidence is passed to the surface mesher.

## 2. Implement and review state_advance

Suggested interface: `state_advance(g,head_actions,mask) -> (g_candidate,applied)`. Keep it pure PyTorch, return a fresh tensor, and keep the normalized command, the feasible physical delta, and the resulting candidate distinct. Your actor already bounds the sum of absolute values within each vector head. Exploration or target smoothing can exceed that budget; apply the same projection to commands reaching the environment. The old managed budgets per update provide a starting point:

| Field | Archived budget and constraint to review |
|---|---|
| Global incidence | 3° per step; stored limits ±18°. |
| Local incidence | 25° summed absolute update, 3° maximum per station, ±10° station envelope and 2° neighboring-station difference on the uniform 25-station grid. |
| Chord | 0.12 summed absolute update; root fixed at 1. Upper bound 1.2, lower bound `0.025+0.68*(1-eta)**1.5` at normalized span `eta`. Chord slope bounded by 3.5 per unit normalized span. |
| Bend and tip | Previously one shared 8° budget. Interior increments bounded by ±25°, accumulated panel direction by ±60°, and tip plus final panel direction by ±90°. Keep the shared budget or explicitly choose separate budgets for the two new heads. |
| Radius | 0.045 summed absolute update; archived bounds ±0.5 and paired upper/lower amplitude sum at least 0.008 away from the seam and leading edge. Pair nodes by angle in the new convention. Decide whether to pin the leading/trailing amplitudes as in the collector. |
| Thickness and pivot | Thickness used 0.35–1.8 with adjacent differences at most 0.12; seed runs used fixed `y=1/9`. Neither is a current action head. |

Convert degrees to radians once. Convert any limit intended as a spatial slope to the actual Lobatto station intervals. Reusing the old per-neighbor angle bound unchanged gives a different spatial limit. Decide which constraints apply at controls and which must also hold on the dense mesh. The old general environment also required at least 40% of initial material volume; the seed collector had a different validity path. If retaining a volume floor, compute volume from the complete oriented strip-capped surface and record its reference at reset.

## 3. Connect the mesher to the backend

If you already have vertices and faces, pass the surface directly to the lower-level backend. Here `eta` is normalized span running from root to tip. The area uses the historical half-wing reference convention.

```python
from wing_backend import evaluate

# verts=(B,L*R,3), faces=(F,3); l_dense and eta share the L mesh stations.
# eta goes from root 0 to tip 1. This is the seed reference-area convention.
area = .22*.95*torch.trapezoid(l_dense[i],eta)
measured = evaluate(run_root,verts[i],faces,engine='steady3d',stations=len(eta),
                    alpha=float(theta_abs[i].item()),area=float(area.item()),ranks=4)
```

Pass one wing in metres and one shared triangle table. The backend detaches tensors at the solver boundary. Root is the first ring at span zero. It cuts the root perimeter out of the symmetry plane and passes the wetted sides and tip triangles to Gmsh. The 3D Gmsh path uses the triangle indices you supply, including the diagonals and tip strips. The standard 50×75 surface uses 7,350 side triangles and 73 triangles per cap. The root cap is replaced by the hole in the symmetry plane. The pressure and velocity fields and force directions use the same global incidence. For 3D, full-wing force equals `2 * 0.5*rho*speed**2 * half_area * coefficient`. The standard constants are density 1.225 kg/m³, kinematic viscosity 1.5e-5 m²/s, speed 10 m/s, chord 0.22 m and span 1.9 m. Record any parameter changes in the request.

* **Steady 3D** uses three Gmsh attempts (8 mm/2 threads, 8 mm/4 threads, 9.1 mm/4 threads), conversion and `checkMesh`. SIMPLE runs 640 iterations with continuation to 1280 within a shared 150 s solver budget. The two successive 40-iteration means must differ by less than 1%, the latest coefficient of variation must be below 1%, and the coefficients must pass the collector’s range checks. Each Gmsh attempt has a 120 s limit. The case file `mesh_attempts.json` records the settings, elapsed time, outcome and native quality issues for each completed attempt. On success, the result identifies the accepted attempt. Conversion and quality checking have separate timeouts. Check raw histories and grid quality before comparing a new discretization with an archived score.
* **2D PIMPLE** takes `evaluate(root,section_xy,engine='pimple2d',alpha=alpha)`, where `section_xy` is one TE-first perimeter in (chord,height) metres. The output force applies to the chosen extrusion depth. Decide how 2D reward relates to the 3D full-wing lift requirement.
* **Structured 3D PIMPLE** takes the same wing inputs with `engine='pimple3d'`. Use a compatible perimeter count divisible by eight for this block topology. The default 75-ring-node production layout goes through the Gmsh route. For straight wings with local twist, supply `reference=(L,R,3)` untwisted rings in CFD coordinates (chord,height,span), and `spin=(pivots,angles)` with pivots in metres, angles in radians. The backend checks that this transform reproduces the supplied wing before shifting the surrounding cells. The block surface and Gmsh triangulations are distinct fidelities. Both transient routes integrate force coefficients over the final quarter in physical time.
* The transient policy checks for slow progress at 45 s, forecasts remaining work starting at 90 s and rechecks every 15 s. This wrapper defaults to a 100 s remaining-work limit; the archived module's internal default was 80 s. The 150 s hard solve cap is independent. A shared `SolveClock` is optional.

## 4. Define the score, reset and step

For seed-compatible full-wing scoring, use the saved lift and drag in newtons. The reference drag 4.473648062171603 N has the same units as measured drag. The 5% lift band ramps up the drag term between 39.24 N and 41.202 N.

```python
def objective(lift_n,drag_n):
    fraction=lift_n/39.24
    gate=min(1.,max(0.,(fraction-1.)/.05))
    return min(fraction,1.)+gate*4.473648062171603/(drag_n+4.473648062171603)
```

This is the historical seed score. Ranking by lowest drag subject to at least 39.24 N lift is a separate query and can select a different wing. Choose which objective you want the actor to optimize. The legacy general environment instead used a change in CL/CD. Rewards can be recalculated from stored measurements at a given geometry and flow condition.

| Event | Proposed environment behavior |
|---|---|
| Reset | Sample the starting design, compute its score from a measurement at matching fidelity, reset the horizon and return the observation plus metadata. Keep a stored baseline and document any reward bias in the start-state sampler. |
| Masked or projected no-op | Reuse the current measurement, advance one decision, give zero score difference. |
| Valid candidate | Run the CFD evaluator once; commit the candidate and return `J_new-J_old`. Persist the input state, action, child geometry and both measurement IDs. |
| Infeasible geometry or confirmed mesh rejection | Legacy option: retain the last valid state, count one decision, apply the agreed penalty (historically −1). Record the attempted command and why it failed. A penalty here teaches the agent about the chosen volume mesher as well as the wing; make that a deliberate choice. |
| Timeout, interrupted run, infrastructure error or unsettled force signal | Archive the attempt and logs. Produce no measured transition or synthetic force. Retry or recover the worker according to training policy. Decide separately if any repeatable geometry-specific failure deserves a penalty. |
| Horizon | The legacy default was 25 decisions and Gym returned `truncated=True`. If “no iterations left” is terminal for your objective, include the remaining decisions in the observation and stop bootstrapping on the final transition. If the limit is only a sampler cutoff, preserve the final observation and bootstrap there. |

For the six-head, 124-action rebuild I propose the critic receives the *masked command actually submitted* in all replay rows, including rejected attempts. Log the feasible/applied physical delta separately. This makes a penalized bad command distinguishable from a genuine no-op. The old Gym path recorded a projected, budget-normalized action. If you choose that convention, apply the same projection to critic inputs in the online and target actor paths and define the rejected-action encoding explicitly.

**Minimal interface for your implementation**

```text
reset(seed, options) -> observation, info
state_advance(geometry, action_heads, mask) -> candidate_geometry, applied_delta
decode_state(candidate_geometry, mesher) -> vertices, faces, half_area, inflow_alpha
step(masked_command) -> observation, reward, terminated, truncated, info
```

Keep raw simulation history at the path in the backend result. In the training database persist a stable case/measurement ID, grid and parameterization version, solver settings, mode, force basis, state, mask, action, next state, physical delta, CL/CD, forces, reward-version identifier, episode boundary flags, and rejection/timeout status. Commit once per training job ID after completion; a retained case directory alone does not deduplicate replay. The backend creates one directory per attempt and leaves its raw files for inspection.

**Archived seed compatibility.** The seed DB uses 151-value uniform-angular controls and 151-value applied deltas, and its action could vary thickness. Your proposed actor uses 124 coordinates; the adapter uses descending Lobatto controls and emits uniform ascending mesh angles. Keep seed supervision with the represented geometry/fidelity. To import a replay transition, check both endpoint geometries, grids, angle signs and action representability. If thickness changed, the six-head actor cannot reproduce that transition. A direct slice or a reshape cannot recover its semantics.

## Sign-off before training

1. Fix the meanings of the 24 local bends, the radial seam, the pinned controls, the local-incidence sign, and the status of thickness. Check with zero action and one active coordinate per head.
2. Confirm mask and budget behavior after exploration noise and near bounds. Distinguish an action delta across RL steps from a spanwise difference between stations. Check that zero action preserves geometry through decoding.
3. Pick the score, material floor, reset distribution and terminal convention. Confirm that replay stores the same action definition the critic sees at training time.
4. Qualify your actual wing surface, triangle diagonals and intended CFD volume grid on representative cases at operating conditions. A closed surface is necessary for this 3D backend; the surrounding CFD cell quality is a separate test. Compare like-for-like boundary conditions, reference areas, solver routes and averaging windows.

## Checks run on OpenFOAM v2412

| Case | Observed result |
|---|---|
| Steady 3D, small test wing | Passed volume-mesh checks and reached the force acceptance criteria at 640 SIMPLE iterations with 8,976 cells. |
| Transient 2D and structured 3D | Both produced force histories. The 3D test exercised near-wing cell rotation with 36,288 cells. These short tests covered the solver interfaces and ended at 0.05 flow passages. |
| Archived `s00265` history | Reproduced the recorded mean lift coefficient (1.56819415457), drag coefficient (0.175333949698), drift and coefficient of variation. A fresh repeat using archived surface diagonals passed mesh checks and reached the time limit before acceptance. |
| 50×75 uniform-angle surface, 24 matched wings | With one 8 mm, three-thread Gmsh attempt, 13 passed, ten failed only on skewness, and one −89° tip surface self-intersected. No Gmsh timeouts were observed. Six of the eight wings that had passed all prior geometry screens also passed the volume check. These counts measure the single-attempt benchmark. |
| Uniform-angle decoder, 512 sampled states | The total-tilt formula placed the outermost tip-ring vertex at 0.95 m to floating-point precision. Eleven surface meshes contained an intersection between nonadjacent triangles, and 222 states exceeded at least one tested dense bound. |
| Updated environment adapter and native mesh checks | Compared all 520 saved states to the benchmark PyTorch decoder. Maximum vertex discrepancy was 6.7e-16 m. The 50×75 straight case `s00078` and twisted case `s00152` both passed OpenFOAM on the first 8 mm, two-thread attempt. These checks ended after volume-mesh validation. |

Before training, decide how `step` should handle dense-envelope violations, true surface intersections, and volume-mesh quality rejections. A skewness rejection can depend on Gmsh's tetrahedra. A flow solve and a settled force history are required for an aerodynamic reward.
