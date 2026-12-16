mod common;

use common::{corpus_path, parse_ou_file};
use pansym98::run_case_file_with_options;
use pansym98::solver::SolveOptions;

fn inviscid_opts() -> SolveOptions {
    SolveOptions {
        enable_viscous: false,
        ..SolveOptions::default()
    }
}

#[test]
fn lab2_naca0008_inviscid_matches_native_ou() {
    let Some(in_path) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let Some(ou_path) = corpus_path("ЛР2/результати/ou/lab2_naca0008_my100.ou") else {
        return;
    };

    let run = run_case_file_with_options(&in_path, inviscid_opts()).expect("solver should succeed");
    let oracle = parse_ou_file(&ou_path);
    let inviscid_oracle: Vec<_> = if oracle.len() == 2 * run.regimes.len() {
        oracle.iter().step_by(2).collect()
    } else {
        oracle.iter().collect()
    };
    assert_eq!(run.regimes.len(), inviscid_oracle.len());

    let mut max_cy_err = 0.0_f64;
    let mut max_cx_err = 0.0_f64;
    let mut max_mz_err = 0.0_f64;
    let mut max_cyv_err = 0.0_f64;
    let mut max_cxv_err = 0.0_f64;
    let mut max_cxind_err = 0.0_f64;
    let mut max_cyind_err = 0.0_f64;
    let mut max_cp_err = 0.0_f64;
    let mut max_vel_err = 0.0_f64;

    for (rs, nat) in run.regimes.iter().zip(inviscid_oracle.iter()) {
        max_cx_err = max_cx_err.max((rs.body_coeffs[0] - nat.body_coeffs[0]).abs());
        max_cy_err = max_cy_err.max((rs.body_coeffs[1] - nat.body_coeffs[1]).abs());
        max_mz_err = max_mz_err.max((rs.body_coeffs[5] - nat.body_coeffs[5]).abs());
        max_cxv_err = max_cxv_err.max((rs.wind_coeffs[0] - nat.wind_coeffs[0]).abs());
        max_cyv_err = max_cyv_err.max((rs.wind_coeffs[1] - nat.wind_coeffs[1]).abs());
        max_cxind_err = max_cxind_err.max((rs.cx_ind - nat.cx_ind.unwrap_or(0.0)).abs());
        max_cyind_err = max_cyind_err.max((rs.cy_ind - nat.cy_ind.unwrap_or(0.0)).abs());

        for blk in &nat.blocks {
            let st = &run.mesh.strips[blk.block_id - 1];
            for (local_i, pt) in blk.panels.iter().enumerate() {
                let pf = &rs.panel_flows[st.panel_start + local_i];
                max_cp_err = max_cp_err.max((pf.cp - pt.cp).abs());
                max_vel_err = max_vel_err
                    .max((pf.velocity.x - pt.u).abs())
                    .max((pf.velocity.y - pt.v).abs())
                    .max((pf.velocity.z - pt.w).abs());
            }
        }
    }

    println!(
        "lab2_naca0008_my100 (48 reg): CX={max_cx_err:.2e} CY={max_cy_err:.2e} MZ={max_mz_err:.2e} CXV={max_cxv_err:.2e} CYV={max_cyv_err:.2e} CXIND={max_cxind_err:.2e} CYIND={max_cyind_err:.2e} Cp={max_cp_err:.2e} Vel={max_vel_err:.2e}"
    );
    assert!(max_cy_err < 1.0e-4);
    assert!(max_cx_err < 1.0e-4);
    assert!(max_mz_err < 1.0e-4);
    assert!(max_cxind_err < 1.0e-4);
    assert!(max_cyind_err < 1.0e-4);
    assert!(max_cp_err < 5.0e-4);
    assert!(max_vel_err < 1.0e-4);
}

#[test]
fn lab2_naca642415_and_sc20714_inviscid_match_native_ou() {
    for case in ["lab2_naca642415_my100", "lab2_sc20714_my100"] {
        let Some(in_path) = corpus_path(&format!("ЛР2/вхідні_файли/{case}.in")) else {
            return;
        };
        let Some(ou_path) = corpus_path(&format!("ЛР2/результати/ou/{case}.ou")) else {
            return;
        };
        let run =
            run_case_file_with_options(&in_path, inviscid_opts()).expect("solver should succeed");
        let oracle = parse_ou_file(&ou_path);
        let inv: Vec<_> = oracle.iter().step_by(2).collect();
        assert_eq!(run.regimes.len(), inv.len());

        let mut max_cy = 0.0_f64;
        let mut max_mz = 0.0_f64;
        let mut max_cxind = 0.0_f64;
        for (rs, nat) in run.regimes.iter().zip(inv.iter()) {
            max_cy = max_cy.max((rs.body_coeffs[1] - nat.body_coeffs[1]).abs());
            max_mz = max_mz.max((rs.body_coeffs[5] - nat.body_coeffs[5]).abs());
            max_cxind = max_cxind.max((rs.cx_ind - nat.cx_ind.unwrap_or(0.0)).abs());
        }
        println!("{case}: CY={max_cy:.2e} MZ={max_mz:.2e} CXIND={max_cxind:.2e}");
        assert!(max_cy < 2.0e-4, "{case} max CY err = {max_cy:.2e}");
        assert!(max_mz < 2.0e-4, "{case} max MZ err = {max_mz:.2e}");
        assert!(max_cxind < 5.0e-5, "{case} max CXIND err = {max_cxind:.2e}");
    }
}

#[test]
fn lab3_falcon_mach_sweep_inviscid_matches_native_ou() {
    for case in ["falcon_h0_m015", "falcon_h0_m030", "falcon_h0_m045"] {
        let Some(in_path) = corpus_path(&format!("ЛР3/вхідні_файли/{case}.in")) else {
            return;
        };
        let Some(ou_path) = corpus_path(&format!("ЛР3/результати/{case}.ou")) else {
            return;
        };
        let run =
            run_case_file_with_options(&in_path, inviscid_opts()).expect("solver should succeed");
        let oracle = parse_ou_file(&ou_path);
        let inv: Vec<_> = oracle.iter().step_by(2).collect();
        assert_eq!(run.regimes.len(), inv.len());

        let mut max_cy = 0.0_f64;
        let mut max_cx = 0.0_f64;
        let mut max_cxind = 0.0_f64;
        for (rs, nat) in run.regimes.iter().zip(inv.iter()) {
            max_cx = max_cx.max((rs.body_coeffs[0] - nat.body_coeffs[0]).abs());
            max_cy = max_cy.max((rs.body_coeffs[1] - nat.body_coeffs[1]).abs());
            max_cxind = max_cxind.max((rs.cx_ind - nat.cx_ind.unwrap_or(0.0)).abs());
        }
        println!("{case}: CX={max_cx:.2e} CY={max_cy:.2e} CXIND={max_cxind:.2e}");
        assert!(max_cy < 2.0e-4, "{case} max CY err = {max_cy:.2e}");
        assert!(max_cx < 1.0e-4, "{case} max CX err = {max_cx:.2e}");
        assert!(max_cxind < 5.0e-5, "{case} max CXIND err = {max_cxind:.2e}");
    }
}

#[test]
fn lab4_base_and_lab5_beta_multi_element_junction_and_sideslip() {
    // Full multi-element aircraft (fuselage + wing + stabilizer + fin + ICO=1 wing-fuselage junction)
    let Some(in4) = corpus_path("ЛР4/вхідні_файли/lab4_base.in") else {
        return;
    };
    let Some(ou4) = corpus_path("ЛР4/результати/lab4_base.ou") else {
        return;
    };
    let run4 = run_case_file_with_options(&in4, inviscid_opts()).expect("lab4_base should solve");
    let oracle4 = parse_ou_file(&ou4);
    let inv4: Vec<_> = oracle4.iter().step_by(2).collect();
    assert_eq!(run4.mesh.strips.len(), 62);
    assert_eq!(run4.mesh.panels.len(), 1419);

    let mut max_cy4 = 0.0_f64;
    let mut max_mz4 = 0.0_f64;
    let mut max_cxind4 = 0.0_f64;
    for (rs, nat) in run4.regimes.iter().zip(inv4.iter()) {
        max_cy4 = max_cy4.max((rs.body_coeffs[1] - nat.body_coeffs[1]).abs());
        max_mz4 = max_mz4.max((rs.body_coeffs[5] - nat.body_coeffs[5]).abs());
        max_cxind4 = max_cxind4.max((rs.cx_ind - nat.cx_ind.unwrap_or(0.0)).abs());
    }
    println!(
        "lab4_base (62 strips, 1419 panels): max_CY_err={max_cy4:.3e}, max_MZ_err={max_mz4:.3e}, max_CXIND_err={max_cxind4:.3e}"
    );
    // Exact 3D open-window wing-fuselage junction + carry-through strip matches native to ~1e-4
    assert!(max_cy4 < 5.0e-4, "lab4_base max CY err = {max_cy4:.3e}");
    assert!(max_mz4 < 5.0e-4, "lab4_base max MZ err = {max_mz4:.3e}");
    assert!(max_cxind4 < 5.0e-4, "lab4_base max CXIND err = {max_cxind4:.3e}");

    // Sideslip Beta = -5..+5 deg wind-axis transform & mirrored carry-through verification
    let Some(in5) = corpus_path("ЛР5/вхідні_файли/lab5_base_beta.in") else {
        return;
    };
    let Some(ou5) = corpus_path("ЛР5/результати/lab5_base_beta.ou") else {
        return;
    };
    let run5 =
        run_case_file_with_options(&in5, inviscid_opts()).expect("lab5_base_beta should solve");
    let oracle5 = parse_ou_file(&ou5);
    let inv5: Vec<_> = oracle5.iter().step_by(2).collect();

    let mut max_wind = [0.0_f64; 6];
    for (rs, nat) in run5.regimes.iter().zip(inv5.iter()) {
        for (k, slot) in max_wind.iter_mut().enumerate() {
            *slot = slot.max((rs.wind_coeffs[k] - nat.wind_coeffs[k]).abs());
        }
    }
    println!(
        "lab5_base_beta (Beta=-5..+5): max WIND errs CXV={:.3e} CYV={:.3e} CZV={:.3e} MXV={:.3e} MYV={:.3e} MZV={:.3e}",
        max_wind[0], max_wind[1], max_wind[2], max_wind[3], max_wind[4], max_wind[5]
    );
    for (k, &err) in max_wind.iter().enumerate() {
        assert!(err < 5.0e-4, "lab5_base_beta wind[{k}] err = {err:.3e}");
    }

    // LR6 clean & 20-deg deflected flap aircraft with shifted DX/DY junction
    for case in ["lab6_clean", "lab6_flap20"] {
        let Some(in6) = corpus_path(&format!("ЛР6/вхідні_файли/{case}.in")) else {
            return;
        };
        let Some(ou6) = corpus_path(&format!("ЛР6/результати/{case}.ou")) else {
            return;
        };
        let run6 = run_case_file_with_options(&in6, inviscid_opts()).expect("lr6 should solve");
        let oracle6 = parse_ou_file(&ou6);
        let inv6: Vec<_> = oracle6.iter().step_by(2).collect();
        let mut max_cy6 = 0.0_f64;
        let mut max_mz6 = 0.0_f64;
        let mut max_cxind6 = 0.0_f64;
        for (rs, nat) in run6.regimes.iter().zip(inv6.iter()) {
            max_cy6 = max_cy6.max((rs.body_coeffs[1] - nat.body_coeffs[1]).abs());
            max_mz6 = max_mz6.max((rs.body_coeffs[5] - nat.body_coeffs[5]).abs());
            max_cxind6 = max_cxind6.max((rs.cx_ind - nat.cx_ind.unwrap_or(0.0)).abs());
        }
        println!("{case}: max_CY_err={max_cy6:.3e}, max_MZ_err={max_mz6:.3e}, max_CXIND_err={max_cxind6:.3e}");
        assert!(max_cy6 < 5.0e-4, "{case} max CY err = {max_cy6:.3e}");
        assert!(max_mz6 < 5.0e-4, "{case} max MZ err = {max_mz6:.3e}");
        assert!(max_cxind6 < 5.0e-4, "{case} max CXIND err = {max_cxind6:.3e}");
    }
}
