//! Formatted `.ou` and `res` aerodynamic report writers.
//!
//! Produces output files matching the historical `Pansym98.exe` formatting
//! conventions (`FUN_004223f8`, `FUN_00424732`, `panel_aero_calc_main`) so that
//! existing Pansym98 post-processing scripts and verification parsers can read
//! Rust-generated `.ou` and `res` files seamlessly.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::model::{AircraftMesh, PansymInput, RegimeSolution};
use crate::output::probes::append_probe_report;
use crate::output::streamlines::append_streamline_report;

/// Format a full Pansym98 `.ou` report for all solved flight regimes.
pub fn format_ou_report(
    input: &PansymInput,
    mesh: &AircraftMesh,
    regimes: &[RegimeSolution],
) -> String {
    let mut out = String::with_capacity(64 * 1024);

    let _ = writeln!(out, " {}", input.config.title);
    let _ = writeln!(
        out,
        " suM={:2} ekR={:2} prN={:2} chR={:2} reG={:3} viS={:3}",
        input.config.symmetry,
        input.config.ground_effect,
        input.config.print_level,
        input.config.ref_dims_mode,
        input.config.regime_count,
        input.config.viscous_iters,
    );

    let full_area = if mesh.symmetry > 0 {
        mesh.ref_dims.ref_area * 2.0
    } else {
        mesh.ref_dims.ref_area
    };

    for sol in regimes {
        let _ = writeln!(
            out,
            " TOCNOSTX = {:12.6E}  CISLO ITERACIJ = {:3}",
            sol.solver_residual, sol.solver_iters
        );
        let _ = writeln!(out, "  NBLOCK={:4}", mesh.strips.len());
        // Native `0x4223f8:685-692`: subtract global transform angles (FIz, FIy) from reported ALPHA/BETA
        let rep_alpha = sol.regime.alpha_deg - mesh.angle_report_offset.z;
        let rep_beta = sol.regime.beta_deg - mesh.angle_report_offset.y;
        let _ = writeln!(
            out,
            " MACH={:10.6}  ALPHA={:10.6}  BETA={:10.6}  H ={:13.6}",
            sol.regime.mach,
            rep_alpha,
            rep_beta,
            sol.regime.ground_height
        );
        let _ = writeln!(
            out,
            " SHAR={:8.4}   BHAR={:8.4}   RAZMAH={:8.4}",
            full_area, mesh.ref_dims.ref_chord, mesh.ref_dims.ref_span
        );
        let _ = writeln!(
            out,
            "  XCT={:10.6}  YCT={:10.6} ZCT={:10.6}",
            mesh.ref_dims.cg.x, mesh.ref_dims.cg.y, mesh.ref_dims.cg.z
        );

        // Per-strip panel velocity & Cp tables when prN >= 1
        if input.config.print_level >= 1 {
            for st in &mesh.strips {
                let _ = writeln!(
                    out,
                    " IBLOCK={:3} KGSS={:3}  AREA={:13.6E}  ISIZE={:4}",
                    st.id, st.kgss, st.strip_area, st.panel_count
                );
                let _ = writeln!(
                    out,
                    " I         X          Y          Z          U          V          W          CP          VN"
                );
                for local_i in 0..st.panel_count {
                    let p_idx = st.panel_start + local_i;
                    let p = &mesh.panels[p_idx];
                    let pf = &sol.panel_flows[p_idx];
                    let _ = writeln!(
                        out,
                        " {:4} {:10.4E} {:10.4E} {:10.4E} {:10.5} {:10.5} {:10.5} {:10.5} {:11.4E}",
                        local_i + 1,
                        p.centroid.x,
                        p.centroid.y,
                        p.centroid.z,
                        pf.velocity.x,
                        pf.velocity.y,
                        pf.velocity.z,
                        pf.cp,
                        pf.vn,
                    );
                }
            }
        }

        // Body-axis aerodynamic coefficients
        let _ = writeln!(
            out,
            "   CX        CY          CZ            MX         MY         MZ"
        );
        let _ = writeln!(out, " cxcymz:SHAR {:11.4}", mesh.ref_dims.ref_area);
        let _ = writeln!(
            out,
            " {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E}",
            sol.body_coeffs[0],
            sol.body_coeffs[1],
            sol.body_coeffs[2],
            sol.body_coeffs[3],
            sol.body_coeffs[4],
            sol.body_coeffs[5],
        );

        // Wind-axis aerodynamic coefficients
        let _ = writeln!(
            out,
            "   CXV       CYV         CZV           MXV        MYV        MZV"
        );
        let _ = writeln!(
            out,
            " {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E}",
            sol.wind_coeffs[0],
            sol.wind_coeffs[1],
            sol.wind_coeffs[2],
            sol.wind_coeffs[3],
            sol.wind_coeffs[4],
            sol.wind_coeffs[5],
        );

        // Viscous boundary-layer friction & Squire-Young drag
        let _ = writeln!(
            out,
            "   CX_TREN={:12.5E}    CX_SK-Y={:12.5E}",
            sol.cx_friction, sol.cx_sky
        );

        // Trefftz-plane induced drag table (`FUN_00424732`)
        let lifting_strips: Vec<_> = sol.strip_aero.iter().filter(|s| s.kgss == 1).collect();
        let _ = writeln!(out, " RASCET INDUKTIWNOGO SOPROTIWLENIQ");
        let _ = writeln!(
            out,
            "   I     ZKT        YKT          GVOR         X          Y   {:3}",
            lifting_strips.len()
        );
        for (idx, st) in lifting_strips.iter().enumerate() {
            let _ = writeln!(
                out,
                " {:4} {:11.6} {:11.6} {:11.6} {:11.6} {:11.6}",
                idx + 1,
                st.te_mid.z,
                st.te_mid.y,
                st.gvor,
                st.ind_x,
                st.ind_y,
            );
        }
        let _ = writeln!(
            out,
            " CXIND={:12.5E}  CYIND={:12.5E}  LAMBDAEF={:10.4}  Cxind+lqmbd.prof={:12.5E}",
            sol.cx_ind, sol.cy_ind, sol.lambda_eff, sol.cx_total_prof
        );

        // Optional off-body velocity probes (`plV > 0`, native `0x4267a4`)
        append_probe_report(&mut out, &sol.probe_results);

        // Optional streamline / contour bands (`lnT > 0`, native `0x42558c`)
        append_streamline_report(&mut out, &sol.streamline_results);
    }

    out
}

/// Format a compact polar summary table (`res` file, native unit 37).
pub fn format_res_summary(regimes: &[RegimeSolution]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "   MACH    ALPHA     BETA         CX          CY          CZ          MX          MY          MZ       CXIND       CYIND    LAMBDAEF     CX_TREN     CX_SK-Y"
    );
    for sol in regimes {
        let _ = writeln!(
            out,
            " {:6.3} {:8.3} {:8.3} {:11.5} {:11.5} {:11.5} {:11.5} {:11.5} {:11.5} {:11.5} {:11.5} {:11.4} {:11.5} {:11.5}",
            sol.regime.mach,
            sol.regime.alpha_deg,
            sol.regime.beta_deg,
            sol.body_coeffs[0],
            sol.body_coeffs[1],
            sol.body_coeffs[2],
            sol.body_coeffs[3],
            sol.body_coeffs[4],
            sol.body_coeffs[5],
            sol.cx_ind,
            sol.cy_ind,
            sol.lambda_eff,
            sol.cx_friction,
            sol.cx_sky,
        );
    }
    out
}

/// Write the formatted `.ou` report to `path`.
pub fn write_ou_file(
    path: &Path,
    input: &PansymInput,
    mesh: &AircraftMesh,
    regimes: &[RegimeSolution],
) -> io::Result<()> {
    fs::write(path, format_ou_report(input, mesh, regimes))
}

/// Write the compact `res` polar summary to `path`.
pub fn write_res_file(path: &Path, regimes: &[RegimeSolution]) -> io::Result<()> {
    fs::write(path, format_res_summary(regimes))
}
