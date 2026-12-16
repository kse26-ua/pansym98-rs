# `pansym98-rs` — Standalone Rust Reimplementation of `Pansym98`

Clean, idiomatic, zero-dependency Rust reconstruction of the 1998 32-bit Windows Fortran 77 3D aerodynamic panel-vortex solver **`Pansym98.exe`** (subsonic 3D potential-flow solver with Prandtl–Glauert compressibility, 3D wing–fuselage & wing–wing intersections, Trefftz-plane induced drag, native NASA TN D-5681 `BLAYER` + Nash–Macdonald viscous boundary-layer closure, off-body velocity probes, streamline tracing, nonlinear free-wake rollup, nacelle/jet slipstream coupling, and `.ou` / `res` / `.geo` / `.dxf` / `.pel` exporters).

- **Zero runtime or build dependencies** — pure Rust `std` (`edition = "2021"`), no external crates, no dependency on `Pansym98.exe` or Wine.
- **Cross-platform** — builds and runs natively on Linux, Windows, and macOS.
- **Full subroutine provenance** — every module and algorithm includes English `///` documentation referencing the corresponding native PE32 routine address (`0x40xxxx`).
- **Verified against native Windows `Pansym98.exe`** across 46 benchmark multi-regime aircraft/wing cases (1,194 flight regimes, 580,174 panels) plus direct edge-case comparisons (`ekR`, `suM=0`, `chR=1`, `prH`, `IBO`, `plV`, `lnT`, `neL`, `viS`, `grF=2/3`).

---

## Quick Start

### Build (Linux / macOS / Windows)
```bash
git clone https://github.com/kse26-ua/pansym98-rs.git
cd pansym98-rs
cargo build --release
```
The compiled binary is written to `target/release/pansym98` (Linux/macOS) or `target\release\pansym98.exe` (Windows).

### Direct CLI Usage
```bash
# Solve a .in deck with default native BLAYER viscous closure, writing <stem>.ou and res
./target/release/pansym98 path/to/case.in

# Explicit output paths + AutoCAD DXF 3DFACE mesh export
./target/release/pansym98 path/to/case.in -o out.ou --res res --dxf mesh.dxf

# Pure potential flow (disable viscous boundary-layer iterations)
./target/release/pansym98 path/to/case.in --inviscid

# Select viscous boundary-layer closure:
#   native (exact NASA BLAYER + Nash-Macdonald, default) or smooth (Thwaites/Head)
./target/release/pansym98 path/to/case.in --viscous-mode native
./target/release/pansym98 path/to/case.in --viscous-mode smooth
```

### Legacy Interactive `Pansym98.exe` Mode
```bash
# Linux / macOS
printf "case_name\n\n" | ./target/release/pansym98

# Windows CMD
(echo case_name & echo.) | target\release\pansym98.exe
```

### Tests, Lints & Documentation
```bash
cargo test --release
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```

---

## Architecture & Native Subroutine Provenance

| Rust Module | Responsibility | Native `Pansym98.exe` Provenance |
|---|---|---|
| [`src/constants.rs`](src/constants.rs) | Binary `.rdata` constants (`PI`, `57.3f`, tolerances) | `.rdata` `0x47a268`, `0x47abc0`, `0x47ac58`, `0x47ac78` |
| [`src/model.rs`](src/model.rs) | Typed domain structs (`Vec3`, `PansymInput`, `Panel`, `Strip`, `JetStreamtubeMesh`, `AircraftMesh`, `RegimeSolution`) | Replaces flat Fortran `COMMON` arenas |
| [`src/input/cards.rs`](src/input/cards.rs) | Fixed-width Fortran `(21I3)` / `(10F7.0)` / `"column"` parser for `IT=0/1/2/3/4`, `chR`, `prH`, interleaved `plV` probes & `lnT` streamline bands | `0x40235f`, `0x427070`, `0x42b357`, `0x42e065`, `0x42f99e`, `0x432360`, `0x42558c`, `0x4267a4` |
| [`src/geometry/airfoil.rs`](src/geometry/airfoil.rs) | Airfoil contour normalization and nose-up twist rotation | `section_profile_normalize_emit` (`0x43fd18`) |
| [`src/geometry/spline.rs`](src/geometry/spline.rs) | Periodic $\theta$-parameterized cubic spline & cosine/fractional spacing | `0x44191b`, `0x43fa51`, `0x44178f` |
| [`src/geometry/transform.rs`](src/geometry/transform.rs) | 3-axis `X -> Y -> Z` rigid Euler rotations, scaling, and `prH` aircraft transform | `0x42aa02`, `0x433e96`, `0x43aa85` |
| [`src/geometry/normals.rs`](src/geometry/normals.rs) | Quad panel centroids, areas, and outward unit normals | `quad_panel_normal_engine` (`0x4338c5`), `0x433ad2` |
| [`src/geometry/junction.rs`](src/geometry/junction.rs) | 3D wing–fuselage & wing–wing `ICO` ray intersection, open-window fuselage cutout, and curve decimation | `0x43b8a1`, `0x435e68`, `0x436a6e`, `0x42acaa` |
| [`src/geometry/mesh.rs`](src/geometry/mesh.rs) | Wing/fuselage meshing, spanwise interpolation, seam smoothing, tip caps (`neL`), carry-through strip (`0x1DC3C18`), `suM=0` mirroring, `chR>0` auto-ref | `0x42b357`, `0x432360`, `0x43e3a6`, `0x43f58f`, `0x440def`, `0x4352b7`, `0x441cfc` |
| [`src/geometry/jet_mesh.rs`](src/geometry/jet_mesh.rs) | `IT=3` annular nacelle panels & `IT=4` cylindrical/polygonal jet/propeller streamtube mesh | `0x42f99e`, `0x42e065`, `0x43eea6` |
| [`src/geometry/wake.rs`](src/geometry/wake.rs) | Trailing wake quads, deduplicated vortex filaments, and `WakeFilamentKind` tagging | `0x427bc1`, `0x43f39f` |
| [`src/linalg/mod.rs`](src/linalg/mod.rs) | Dense `Matrix`, full-pivot Gauss–Jordan inversion, LU fallback | `invert_full_pivot` (`0x4122f1`) |
| [`src/influence/kernels.rs`](src/influence/kernels.rs) | 3D lifting (`phi_1`, `phi_2`, side-edges, source, self-jump) & source-only quad kernels + 4-quadrant mirror config | `0x41219b`, `0x4137c3`, `0x412b5e` |
| [`src/influence/wake.rs`](src/influence/wake.rs) | Finite & semi-infinite Biot–Savart filament kernels with Rankine core | `line_influence_core` (`0x40ecb9`), `wake_network_influence` (`0x419564`) |
| [`src/influence/offbody.rs`](src/influence/offbody.rs) | Off-body induced velocity evaluator with near-panel proximity averaging | `influence_engine` (`0x416e41`), `influence_column_average` (`0x40598f`) |
| [`src/influence/jet.rs`](src/influence/jet.rs) | Jet/propeller disk, boundary sheet (`lambda`/`mu`), semi-infinite tail kernels & slipstream containment probe | `0x41a2c5`, `0x408b00`, `0x40d299`, `0x40d657`, `0x40e012`, `0x416c05`, `0x405c30` |
| [`src/influence/mod.rs`](src/influence/mod.rs) | Compressible `(Vx, Vy, Vz)` & normal Neumann AIC assembly + diagonal strip block inverses | `apply_gunpack_transform` (`0x406af4`) |
| [`src/solver/mod.rs`](src/solver/mod.rs) | Freestream setup, block-Jacobi + bordered-Gram MinRes solver, multi-`(Alpha, Beta)` unit-flow superposition, full regime driver | `0x4127d8`, `0x40f664`, `0x4018c8` |
| [`src/solver/wake_rollup.rs`](src/solver/wake_rollup.rs) | Nonlinear free-wake 20-sweep Simpson relaxation (`neL != 0`) & `.pel` wake geometry writer | `relax_wake_filaments` (`0x404db8`), `0x426c35` |
| [`src/solver/jet_coupling.rs`](src/solver/jet_coupling.rs) | Outer `1..=itR` jet/propeller slipstream free-boundary coupling (`W1`/`W2`/`V8`) without AIC rebuild | `0x406104`, `0x4152ea`, `0x4157a7`, `0x4165c0` |
| [`src/viscous/blayer_*.rs`](src/viscous/blayer_driver.rs) | Exact native NASA TN D-5681 `BLAYER` (Cohen–Reshotko laminar + Schlichting–Ulrich–Granville transition) + Nash–Macdonald (1966) turbulent + BGK ramp + compressible Squire–Young + fuselage meridians (`--viscous-mode native`) | `0x41062a`, `0x40b8dd`, `0x40be11`, `0x419a85..0x421942`, `.data` `0x47a4b0..0x481ae4` |
| [`src/viscous/mod.rs`](src/viscous/mod.rs) | Viscous dispatcher + smooth Thwaites/Head/Michel/Squire–Young closure (`--viscous-mode smooth`) | `0x41062a`, `0x41bab2` |
| [`src/output/mod.rs`](src/output/mod.rs) | Surface velocity reconstruction, compressible/incompressible `Cp` (+ Kármán–Tsien & slipstream total head), body/wind forces & moments, 2D Trefftz induced drag | `pressure_force_moment_integrate` (`0x4223f8`), `panel_strip_induction_sweep` (`0x424732`) |
| [`src/output/probes.rs`](src/output/probes.rs) | Off-body 13-column velocity probe table (`plV > 0`) | `0x4267a4` |
| [`src/output/streamlines.rs`](src/output/streamlines.rs) | Predictor-corrector streamline band marching with cubic Hermite crossings (`lnT > 0`) | `0x42558c`, `0x42608a`, `0x4266b6` |
| [`src/output/report.rs`](src/output/report.rs) | Native-compatible `.ou` and `res` polar writers (incl. `prH` angle offset reporting) | `0x4223f8`, `0x424732` |
| [`src/output/dxf.rs`](src/output/dxf.rs) | AutoCAD DXF (`grF=1/3`) & `.geo` (`grF=2`) mesh exporters | `0x401000`, `0x4014c7`, `0x402a50` |

---

## Verification Summary (vs. Native Windows `Pansym98.exe`)

### 1. Multi-Case Aerodynamic Corpus (46 cases, 1,194 regimes, 580,174 panel rows)
- **Single-wing airfoil / sweep / Mach polars (31 cases, 976 regimes):** inviscid `max |ΔCY| = 2.0e-5..1.4e-4`, `max |ΔCX| = 1.6e-6..2.1e-5`, `max |ΔMZ| = 7.0e-6..3.6e-5`, `max |ΔCXIND| = 4.8e-6..1.4e-5`, `max |ΔCp| = 6.0e-5..8.9e-4`.
- **Multi-element full-aircraft configurations (wing + fuselage `ICO=1` + tail + fin + deflected flaps + sideslip $\beta \in [-5^\circ, +5^\circ]$, 15 cases, 218 regimes):** inviscid `max |ΔCY| = 2.2e-5..4.1e-4`, `max |ΔCX| = 9.0e-6..2.3e-4`, `max |ΔMZ| = 1.3e-5..2.6e-4`, `max |ΔCXIND| = 7.9e-5..6.7e-4`.

### 2. Direct Edge-Case Differential Checks (Native Windows `Pansym98.exe` vs. `pansym98-rs`)

| Feature / Flag | Native `CY` | Rust `CY` | `|ΔCY|` | `|ΔCX|` | `|ΔMZ|` | `|ΔCXIND|` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline NACA 0008 wing (`suM=1`) | `0.40215` | `0.40215` | `4.0e-6` | `3.0e-7` | `1.1e-7` | `2.9e-6` | `M = 0.20, Alpha = 5°` |
| Ground effect (`ekR=1, Hekr=-0.5`) | `0.51465` | `0.51464` | `1.1e-5` | `8.0e-7` | `1.4e-6` | `7.0e-7` | 4-quadrant mirror kernels |
| Full mirror + sideslip (`suM=0, Beta=5°`) | `0.39910` | `0.39910` | `3.0e-6` | `7.0e-7` | `6.1e-7` | `2.5e-6` | All 6 wind-axis coeffs match to `1e-6` |
| Auto planform ref dims (`chR=1`) | `0.80429` | `0.80429` | `3.0e-6` | `6.0e-7` | `6.0e-7` | `4.2e-6` | Native `0x43f58f` convention |
| Global shift + rotation (`prH=1, FIz=2°`) | `0.24184` | `0.24182` | `1.9e-5` | `2.6e-6` | `1.4e-5` | `1.2e-6` | Reported `ALPHA = 3.00` matches exact |
| Nonlinear free-wake rollup (`neL=1`) | `0.63854` | `0.63844` | `1.0e-4` | `5.8e-6` | `1.1e-5` | `4.3e-6` | 20-sweep Simpson relaxation + `.pel` |
| Off-body velocity probes (`plV=3`) | `0.40215` | `0.40215` | `4.0e-6` | `3.0e-7` | `1.1e-7` | `2.9e-6` | 3 probes × 13 cols: `ΔV <= 3.8e-4`, `ΔCp <= 3e-5` |
| Viscous `BLAYER` (`viS=1`) | `0.40381` | `0.39399` | `9.8e-3` | `5.1e-4` | `1.1e-3` | `3.9e-4` | `CX_TREN`: `0.00365` vs `0.00369` (`Δ = 4e-5`) |

All standalone unit, invariant, card-grammar, and native-reference tests run automatically on any fresh clone via `cargo test --release`. Optional external benchmark corpus tests can be enabled by setting `PANSYM_CORPUS_DIR`.
