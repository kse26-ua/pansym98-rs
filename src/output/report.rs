//! Formatted `.ou` and `res` aerodynamic report writers.
//!
//! Produces output files matching the historical `Pansym98.exe` formatting
//! conventions (`FUN_004223f8`, `FUN_00424732`, `panel_aero_calc_main`) including
//! the mesh topology summary (`NBLOCK NBLKS NBLKL KGSS KGSL`, `NPS`), per-regime
//! preambles, singularity vectors (`re{enie`), `IBLOCK` panel tables, both `NBL`
//! per-strip load & geometry tables (`X..CZ` and `MX..CHORD..AREA..XB..ZB`),
//! body/wind integral coefficients, Trefftz-plane induced drag (`SUMMARNYE HARAKTERISTIKI`),
//! and viscous coupling iteration history (`WQZKIJ ZAHOD NOMER 1..viS`).

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::model::{
    AircraftMesh, ElementSpec, PanelFlow, PansymInput, RegimeSolution, StripAero,
};
use crate::output::probes::append_probe_report;
use crate::output::streamlines::append_streamline_report;

/// Write one complete pass block (`NBLOCK`, `MACH/ALPHA/BETA/H`, `SHAR/BHAR/RAZMAH`, `XCT`,
/// `re{enie`, `IBLOCK`, `NBL` Table 1 & Table 2, `CX..MZ`, `CXV..MZV`, `CX_TREN`, `RASCET`,
/// `SUMMARNYE HARAKTERISTIKI`, `CXIND`).
#[allow(clippy::too_many_arguments)]
fn write_full_pass_block(
    out: &mut String,
    input: &PansymInput,
    mesh: &AircraftMesh,
    full_area: f64,
    mach: f64,
    rep_alpha: f64,
    rep_beta: f64,
    ground_height: f64,
    solver_residual: f64,
    solver_iters: usize,
    panel_flows: &[PanelFlow],
    strip_aero: &[StripAero],
    body_coeffs: &[f64; 6],
    wind_coeffs: &[f64; 6],
    cx_friction: f64,
    cx_sky: f64,
    cx_ind: f64,
    cy_ind: f64,
    lambda_eff: f64,
    cx_total_prof: f64,
) {
    let _ = writeln!(
        out,
        " TOCNOSTX = {:12.6E}  CISLO ITERACIJ = {:3}",
        solver_residual, solver_iters
    );
    let _ = writeln!(out, "  NBLOCK={:4}", mesh.strips.len());
    let _ = writeln!(
        out,
        " MACH={:10.6}  ALPHA={:10.6}  BETA={:10.6}  H ={:13.6}",
        mach, rep_alpha, rep_beta, ground_height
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

    if input.config.print_level >= 1 {
        // Solved panel singularity vector (`re{enie`, 5 columns per line)
        let _ = writeln!(
            out,
            " ********************** re{{enie *******************************"
        );
        for chunk in panel_flows.chunks(5) {
            for pf in chunk {
                let _ = write!(out, " {:11.6}", pf.strength);
            }
            out.push('\n');
        }

        // Per-strip panel velocity & Cp tables (`IBLOCK`)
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
                if let (Some(p), Some(pf)) = (mesh.panels.get(p_idx), panel_flows.get(p_idx)) {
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

        // Per-strip NBL Table 1: dimensional force/q (X,Y,Z), CG moments (MX,MY,MZ), strip coeffs (CX,CY,CZ)
        let _ = writeln!(
            out,
            " NBL     X         Y           Z         MX         MY         MZ         CX          CY          CZ    KGSS"
        );
        for sa in strip_aero {
            let _ = writeln!(
                out,
                "{:4} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E}{:3}",
                sa.strip_id,
                sa.force_xyz.x,
                sa.force_xyz.y,
                sa.force_xyz.z,
                sa.moment_cg.x,
                sa.moment_cg.y,
                sa.moment_cg.z,
                sa.cx,
                sa.cy,
                sa.cz,
                sa.kgss,
            );
        }

        // Per-strip NBL Table 2: local moments (MX,MY,MZ), resultant force CN, CHORD, AREA, (XB,YB,ZB), KGSS
        let _ = writeln!(
            out,
            " NBL       MX         MY     MZ         CN         CHORD       AREA      XB       YB         ZB        KGSS"
        );
        for sa in strip_aero {
            let _ = writeln!(
                out,
                "{:5} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E} {:10.4E}{:3}",
                sa.strip_id,
                sa.moment_local.x,
                sa.moment_local.y,
                sa.moment_local.z,
                sa.nbl_cn,
                sa.chord,
                sa.area,
                sa.ref_pt.x,
                sa.ref_pt.y,
                sa.ref_pt.z,
                sa.kgss,
            );
        }
    }

    write_integral_coeff_block(
        out,
        mesh.ref_dims.ref_area,
        body_coeffs,
        wind_coeffs,
        cx_friction,
        cx_sky,
    );

    // Trefftz-plane induced drag table (`FUN_00424732`)
    let lifting_strips: Vec<_> = strip_aero.iter().filter(|s| s.kgss == 1).collect();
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
    let _ = writeln!(out, " SUMMARNYE HARAKTERISTIKI");
    let _ = writeln!(
        out,
        " CXIND={:12.5E}  CYIND={:12.5E}  LAMBDAEF={:10.4}  Cxind+lqmbd.prof={:12.5E}",
        cx_ind, cy_ind, lambda_eff, cx_total_prof
    );
}

fn write_integral_coeff_block(
    out: &mut String,
    half_ref_area: f64,
    body_coeffs: &[f64; 6],
    wind_coeffs: &[f64; 6],
    cx_friction: f64,
    cx_sky: f64,
) {
    let _ = writeln!(
        out,
        "   CX        CY          CZ            MX         MY         MZ"
    );
    let _ = writeln!(out, " cxcymz:SHAR {:11.4}", half_ref_area);
    let _ = writeln!(
        out,
        " {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E}",
        body_coeffs[0],
        body_coeffs[1],
        body_coeffs[2],
        body_coeffs[3],
        body_coeffs[4],
        body_coeffs[5],
    );
    let _ = writeln!(
        out,
        "   CXV       CYV         CZV           MXV        MYV        MZV"
    );
    let _ = writeln!(
        out,
        " {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E} {:12.5E}",
        wind_coeffs[0],
        wind_coeffs[1],
        wind_coeffs[2],
        wind_coeffs[3],
        wind_coeffs[4],
        wind_coeffs[5],
    );
    let _ = writeln!(
        out,
        "   CX_TREN={:12.5E}    CX_SK-Y={:12.5E}",
        cx_friction, cx_sky
    );
}

/// Format a full Pansym98 `.ou` report for all solved flight regimes.
pub fn format_ou_report(
    input: &PansymInput,
    mesh: &AircraftMesh,
    regimes: &[RegimeSolution],
) -> String {
    let mut out = String::with_capacity(128 * 1024);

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

    // Native mesh topology summary header (`ELEMENT KOMPANOBKI`, `NBLOCK NBLKS NBLKL KGSS KGSL`, `NPS`)
    for elem in &input.elements {
        match elem {
            ElementSpec::Wing(w) => {
                let _ = writeln!(
                    out,
                    " ELEMENT KOMPANOBKI TIPA \"KRILO\", EGO NOMER NE={:3}",
                    w.id.abs()
                );
            }
            ElementSpec::Fuselage(f) => {
                let _ = writeln!(
                    out,
                    " ELEMENT KOMPANOBKI TIPA \"FUZELAG\", EGO NOMER NE={:3}",
                    f.id.abs()
                );
                for &wing_id in f.ncoe.iter().take(f.ico.max(0) as usize) {
                    if wing_id != 0 {
                        let _ = writeln!(
                            out,
                            " PROIZVEDENO SOPRIAJENIE ELEMENTOV KOMPONOVKI TIPA FUSELAG EGO NOMER ={:3} I TIPA KRILO EGO NOMER {:3}",
                            f.id.abs(),
                            wing_id.abs()
                        );
                    }
                }
            }
            ElementSpec::Nacelle(n) => {
                let _ = writeln!(
                    out,
                    " ELEMENT KOMPANOBKI TIPA \"GONDO\", EGO NOMER NE={:3}",
                    n.id.abs()
                );
            }
            ElementSpec::Jet(j) => {
                let _ = writeln!(
                    out,
                    " ELEMENT KOMPANOBKI TIPA \"STRUQ\", EGO NOMER NE={:3}",
                    j.id.abs()
                );
            }
        }
    }

    let wake_filaments = mesh.wake_filaments.len();
    let wake_segs = mesh
        .wake_filaments
        .first()
        .map(|f| f.points.len().saturating_sub(1))
        .unwrap_or(0);
    let _ = writeln!(
        out,
        "\n  WIHREWIH ZGUTOW {:4}  NA NIH PALOCHEK {:4}\n",
        wake_filaments, wake_segs
    );
    let _ = writeln!(out, "      NBLOCK    NBLKS    NBLKL    KGSS    KGSL");
    for st in &mesh.strips {
        let _ = writeln!(
            out,
            "{:11}{:10}{:10}{:10}{:10}",
            st.id,
            st.panel_count,
            st.wake_panel_count.max(1),
            st.kgss,
            st.kgss
        );
    }
    let _ = writeln!(
        out,
        " CYMMARHOE KOLICHESTVO PANELEI  NPS={:5}",
        mesh.panels.len()
    );

    let full_area = if mesh.symmetry > 0 {
        mesh.ref_dims.ref_area * 2.0
    } else {
        mesh.ref_dims.ref_area
    };

    let mut prev_matrix_key: Option<(i32, i32, i32)> = None;

    for sol in regimes {
        let rep_alpha = sol.regime.alpha_deg - mesh.angle_report_offset.z;
        let rep_beta = sol.regime.beta_deg - mesh.angle_report_offset.y;

        let matrix_key = (
            (sol.regime.mach * 10_000.0).round() as i32,
            (sol.regime.beta_deg * 1_000.0).round() as i32,
            (sol.regime.ground_height * 1_000.0).round() as i32,
        );
        if prev_matrix_key != Some(matrix_key) {
            let _ = writeln!(out, "  \n      MATRICA NABIRAETSIA ZANOWO \n  ");
            prev_matrix_key = Some(matrix_key);
        }
        let _ = writeln!(out, "     CHISLO MAHA    ={:13.6}", sol.regime.mach);
        let _ = writeln!(out, "     UGOL ATAKI     ={:14.7}", rep_alpha);
        let _ = writeln!(out, "     UGOL SKOLZENIA ={:14.7}", rep_beta);
        let _ = writeln!(out, "   WISOTA NAD EKRANOM ={:12.5}\n  ", sol.regime.ground_height);

        if let Some(ref inv) = sol.inviscid_pass {
            // 1) Initial inviscid pass (matches native `Pansym98` first pass before `WQZKIJ ZAHOD`)
            write_full_pass_block(
                &mut out,
                input,
                mesh,
                full_area,
                sol.regime.mach,
                rep_alpha,
                rep_beta,
                sol.regime.ground_height,
                inv.solver_residual,
                inv.solver_iters,
                &inv.panel_flows,
                &inv.strip_aero,
                &inv.body_coeffs,
                &inv.wind_coeffs,
                0.0,
                0.0,
                inv.cx_ind,
                inv.cy_ind,
                inv.lambda_eff,
                inv.cx_total_prof,
            );

            // 2) Intermediate viscous iterations `WQZKIJ ZAHOD NOMER 1 .. viS-1`
            let total_visc = sol.viscous_history.len();
            for rec in sol.viscous_history.iter().take(total_visc.saturating_sub(1)) {
                let _ = writeln!(out, "\n   WQZKIJ ZAHOD NOMER {:2}\n", rec.iter);
                let _ = writeln!(
                    out,
                    " TOCNOSTX = {:12.6E}  CISLO ITERACIJ = {:3}",
                    rec.solver_residual, rec.solver_iters
                );
                write_integral_coeff_block(
                    &mut out,
                    mesh.ref_dims.ref_area,
                    &rec.body_coeffs,
                    &rec.wind_coeffs,
                    rec.cx_friction,
                    rec.cx_sky,
                );
            }

            // 3) Final converged viscous pass `WQZKIJ ZAHOD NOMER viS` with updated IBLOCK & NBL tables
            if let Some(last) = sol.viscous_history.last() {
                let _ = writeln!(out, "\n   WQZKIJ ZAHOD NOMER {:2}\n", last.iter);
            }
            write_full_pass_block(
                &mut out,
                input,
                mesh,
                full_area,
                sol.regime.mach,
                rep_alpha,
                rep_beta,
                sol.regime.ground_height,
                sol.solver_residual,
                sol.solver_iters,
                &sol.panel_flows,
                &sol.strip_aero,
                &sol.body_coeffs,
                &sol.wind_coeffs,
                sol.cx_friction,
                sol.cx_sky,
                sol.cx_ind,
                sol.cy_ind,
                sol.lambda_eff,
                sol.cx_total_prof,
            );
        } else {
            // Pure inviscid run (`viS == 0`)
            write_full_pass_block(
                &mut out,
                input,
                mesh,
                full_area,
                sol.regime.mach,
                rep_alpha,
                rep_beta,
                sol.regime.ground_height,
                sol.solver_residual,
                sol.solver_iters,
                &sol.panel_flows,
                &sol.strip_aero,
                &sol.body_coeffs,
                &sol.wind_coeffs,
                sol.cx_friction,
                sol.cx_sky,
                sol.cx_ind,
                sol.cy_ind,
                sol.lambda_eff,
                sol.cx_total_prof,
            );
        }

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::build_aircraft_mesh;
    use crate::input::parse_input_str;
    use crate::solver::solve_all_regimes;

    #[test]
    fn format_ou_report_emits_topology_nbl_tables_and_viscous_passes() {
        let deck = "\
Unit Test Wing Viscous
suMekRprNchRreGplVreAitRdsGgrFneLlnTprHviS
  1  0  1 -1  1  0  1  0  0  1  0  0  0  3
<Sk   >< Bk  >< Lk  >< Xc  >< Yc  >< Zc  >< rvr >< dp  >< xend>< Smid><dAlfk><Cx
    4.0    1.0    4.0    0.0    0.0    0.0   50.5    1.0   40.0    0.0    0.0
NACA 0012
  0  0  1  2  0  9  0  0  0
NE NTE NP IB IK NU IS IM IP
< X%  >
 1000.0  750.0  500.0  250.0    0.0  250.0  500.0  750.0 1000.0
< Y%  >
    0.0  -31.4  -52.9  -59.4    0.0   59.4   52.9   31.4    0.0
Main Wing
 -1  2  0  2 -5  1  4  0  0  0  0  0  0  0  0  0  0
 NE IT IB NS NU II NI UI NL IC IM IPIMEICO N1 N2 N3
< NP  >< Xm  >< Ym  >< Zm  ><Ch m >< Fi  >
  1    0.00   0.00   0.00   1.00   0.00

  1    0.00   0.00   2.00   1.00   0.00
<nZ%  >
  0.00   0.33   0.67   1.00
ANGPEL
  0.0    1.0    0.0    0.0
KRIGHTS
  1  1  0
Mach   Alf    Beta   Hekr   W1     W2     V8     Reinol
   0.20   4.00   0.00   0.00   0.50   0.50   0.50  3.000
<     ><     ><     ><     ><     ><     ><     ><     >
";
        let input = parse_input_str(deck).expect("valid deck");
        let mesh = build_aircraft_mesh(&input);
        let sols = solve_all_regimes(&input, &mesh).expect("solve");
        assert_eq!(sols.len(), 1);
        assert!(sols[0].inviscid_pass.is_some());
        assert_eq!(sols[0].viscous_history.len(), 3);

        // Verify StripAero NBL identities: force_xyz = coeff * area, nbl_cn = |force_xyz|
        for sa in &sols[0].strip_aero {
            assert!((sa.force_xyz.y - sa.cy * sa.area).abs() < 1e-10);
            assert!((sa.nbl_cn - sa.force_xyz.norm()).abs() < 1e-12);
            assert!(sa.chord > 0.99 && sa.area > 0.5);
        }

        let ou = format_ou_report(&input, &mesh, &sols);
        assert!(ou.contains("ELEMENT KOMPANOBKI TIPA \"KRILO\""));
        assert!(ou.contains("NBLOCK    NBLKS    NBLKL    KGSS    KGSL"));
        assert!(ou.contains("CYMMARHOE KOLICHESTVO PANELEI  NPS="));
        assert!(ou.contains("********************** re{enie *******************************"));
        assert!(ou.contains("NBL     X         Y           Z         MX         MY         MZ         CX          CY          CZ    KGSS"));
        assert!(ou.contains("NBL       MX         MY     MZ         CN         CHORD       AREA      XB       YB         ZB        KGSS"));
        assert!(ou.contains("SUMMARNYE HARAKTERISTIKI"));
        assert!(ou.contains("WQZKIJ ZAHOD NOMER  1"));
        assert!(ou.contains("WQZKIJ ZAHOD NOMER  3"));
    }
}
