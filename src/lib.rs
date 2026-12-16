//! Standalone, idiomatic Rust reimplementation of `Pansym98.exe` (TsAGI/KPI
//! 3D subsonic potential-flow panel-vortex solver with Trefftz-plane induced
//! drag and boundary-layer friction closure).
//!
//! Every algorithmic stage preserves direct traceability to the original 1998
//! PE32 Fortran 77 executable (`0x40xxxx` subroutine addresses) while replacing
//! flat Fortran `COMMON` arenas with strongly typed Rust structures.

pub mod constants;
pub mod geometry;
pub mod influence;
pub mod input;
pub mod linalg;
pub mod model;
pub mod output;
pub mod solver;
pub mod viscous;

use std::path::Path;

use crate::geometry::mesh::build_aircraft_mesh;
use crate::input::parse_input_file;
use crate::linalg::SingularMatrixError;
use crate::model::{AircraftMesh, PansymInput, RegimeSolution};
use crate::solver::{solve_all_regimes_with_options, SolveOptions};

/// Complete result of parsing, meshing, and solving a Pansym98 `.in` case.
#[derive(Debug, Clone)]
pub struct PansymRun {
    pub input: PansymInput,
    pub mesh: AircraftMesh,
    pub regimes: Vec<RegimeSolution>,
}

/// Parse a `.in` file, assemble the 3D panel mesh, and solve all flight regimes
/// with default options (inviscid + viscous boundary-layer closure when `viS != 0`).
pub fn run_case_file(path: &Path) -> Result<PansymRun, String> {
    run_case_file_with_options(path, SolveOptions::default())
}

/// Parse a `.in` file, assemble the 3D panel mesh, and solve all flight regimes
/// with explicit [`SolveOptions`].
pub fn run_case_file_with_options(
    path: &Path,
    options: SolveOptions,
) -> Result<PansymRun, String> {
    let input = parse_input_file(path).map_err(|e| format!("parse error: {e}"))?;
    let mesh = build_aircraft_mesh(&input);
    let regimes = solve_all_regimes_with_options(&input, &mesh, options)
        .map_err(|e: SingularMatrixError| format!("solver error: {e}"))?;
    Ok(PansymRun {
        input,
        mesh,
        regimes,
    })
}
