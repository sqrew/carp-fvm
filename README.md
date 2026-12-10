# carp-fvm

Conservative matched-pair Finite-Volume (`FVM`), cross-scale coupled-field, and 3D Cut-Cell Continuum CFD / Reintegration-Tracking library for Carp, built cleanly on [`carp-slab`](../carp-slab), [`carp-blas`](../carp-blas), [`carp-tlas`](../carp-tlas), and [`carp-ecs-lite`](../carp-ecs-lite):

- **Decoupled Matter Cell (`FvmCell` / `FvmMatter`)**: Partitioned `1.0` volume-simplex cell (`sol_fill + liq_fill + gas_fill <= 65535`) *without* per-voxel temperature riding inside the matter struct. Solid and calm-liquid `4³` bricks stay `100%` inline `FOLD_BIT`-folded even while smooth thermal gradients conduct across an overlapping coarser Heat `BLAS`, unfolding *only* at the melting/boiling front where `T(world_pos)` crosses `T_melt` or `T_boil`.
- **Data-Driven Material & Reaction Tables (`fvm_lut.carp`)**: Register arbitrary custom substances (`FvmMaterialTable`) and phase-pair reactions (`FvmReactionTable`), plus `FvmThermalLink` (`implements zero` for `ECS.defworld`).
- **Bit-Exact Matched-Pair Solvers (`fvm_solver.carp`)**:
  - `FvmSolver.step-scalar-diffusion!` — `Δ = 0` matched-pair diffusion/conduction over any `1-word` `PyramidBlas64` field with automatic `FOLD_BIT` re-folding.
  - `FvmSolver.step-coupled-matter!` — `Δ = 0` matched-pair gravity/hydrostatic liquid flow, conservative gas counter-displacement, Archimedes buoyancy swaps, buoyant gas plumes, `FvmReactionTable` alchemy, and cross-scale `TLAS`-mapped thermal phase flips.
- **3D Cut-Cell Continuum Hydrodynamics & Reintegration Transport (`fvm_continuum.carp` + `fvm_continuum_wgsl.carp`)**:
  - **Cut-Cell SDF Porosity ($\alpha$) & 6 Staggered Face Apertures ($\beta_{a,\pm}$)** with small-cell capacity guard $\alpha_{\text{inv}} = 1 / \max(0.14, \alpha)$ and zero normal wall penetration.
  - **3D Cut-Cell Damped Artificial-Compressibility Navier-Stokes + Thermal Plume Solver** (`FvmContinuum.step-navier-stokes!` / `FvmContinuumWGSL.navier-stokes-plume-wgsl`): antisymmetric face divergence, Jacobi-smoothed pseudo-compressibility pressure projection, donor-cell upwind momentum & thermal advection, aperture-weighted viscosity, **3D Fedkiw–Stam–Jensen vorticity confinement**, and Rayleigh–Bénard Boussinesq buoyancy.
  - **19-Point $O(k^4)$-Isotropic Convex Diffusion + Cut-Cell Zero-Seepage Advection-Diffusion** (`FvmContinuum.step-advection-diffusion!` / `FvmContinuumWGSL.isotropic19-advdiff-wgsl`): `1/12` faces + `1/24` edges away from walls, seamlessly switching to aperture-weighted zero-seepage Neumann near curved SDF walls.
  - **27-Tap Partition-of-Unity Trilinear Tent Gather Reintegration** (`FvmContinuum.step-tent-gather!` / `FvmContinuumWGSL.tent27-gather-wgsl`): exact `< 1e-13` mass conservation across arbitrary sub-voxel velocity fields $|\mathbf{v}| < 1$ with curved-SDF tangential slip and saturated-pool/wall frontier displacement clamping.
- **`FvmWGSL` (`fvm_wgsl.carp`)**: Compiles any `FvmMaterialTable` directly into WGSL lookup functions alongside Dawn/Tint-strict cell & `FOLD_BIT` codecs.

## Usage

```clojure
(load "../carp-fvm/carp-fvm.carp")
```
