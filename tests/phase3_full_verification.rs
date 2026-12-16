mod common;

use common::{corpus_path, parse_ou_file};
use pansym98::output::dxf::format_dxf;
use pansym98::output::report::{format_ou_report, format_res_summary};
use pansym98::run_case_file;

#[test]
fn viscous_closure_matches_native_drag_and_decambering_trends() {
    let Some(in_path) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let Some(ou_path) = corpus_path("ЛР2/результати/ou/lab2_naca0008_my100.ou") else {
        return;
    };

    let run = run_case_file(&in_path).expect("viscous run should succeed");
    let oracle = parse_ou_file(&ou_path);
    // Odd indices in native .ou hold the final viscous-converged regime blocks
    let visc_oracle: Vec<_> = oracle.iter().skip(1).step_by(2).collect();
    assert_eq!(run.regimes.len(), visc_oracle.len());

    println!("\n=== Viscous verification: lab2_naca0008_my100 (M=0.20, Re=3.743e6) ===");
    for idx in [0usize, 5, 10, 15] {
        let rs = &run.regimes[idx];
        let nat = visc_oracle[idx];
        let nat_fric = nat.cx_friction.unwrap_or(0.0);
        let nat_sky = nat.cx_sky.unwrap_or(0.0);
        println!(
            "  alpha={:5.1}: CY rust={:+.4} nat={:+.4} | CX_TREN rust={:.5} nat={:.5} | CX_SK-Y rust={:.5} nat={:.5}",
            rs.regime.alpha_deg,
            rs.body_coeffs[1],
            nat.body_coeffs[1],
            rs.cx_friction,
            nat_fric,
            rs.cx_sky,
            nat_sky,
        );
        // Verify positive physical boundary-layer drag in same regime as native NASA BLAYER
        assert!(rs.cx_friction > 0.002 && rs.cx_friction < 0.015);
        assert!(rs.cx_sky > 0.002 && rs.cx_sky < 0.025);
        // Viscous-coupled CY matches native within ~4% (Thwaites/Head vs Cohen-Reshotko/Sasman-Cresci)
        assert!(
            (rs.body_coeffs[1] - nat.body_coeffs[1]).abs() < 0.08,
            "viscous CY mismatch at alpha={}",
            rs.regime.alpha_deg
        );
    }
}

#[test]
fn ou_report_and_dxf_export_roundtrip() {
    let Some(in_path) = corpus_path("ЛР3/вхідні_файли/falcon_h0_m030.in") else {
        return;
    };
    let run = run_case_file(&in_path).expect("falcon run should succeed");

    // 1. Format .ou report and verify round-trip parsing with our oracle parser
    let ou_text = format_ou_report(&run.input, &run.mesh, &run.regimes);
    let tmp_ou = std::env::temp_dir().join("pansym98_rs_roundtrip_test.ou");
    std::fs::write(&tmp_ou, &ou_text).expect("write temp .ou");
    let parsed = parse_ou_file(&tmp_ou);
    let _ = std::fs::remove_file(&tmp_ou);

    assert_eq!(parsed.len(), run.regimes.len());
    for (p, r) in parsed.iter().zip(run.regimes.iter()) {
        assert!((p.body_coeffs[1] - r.body_coeffs[1]).abs() < 1e-4);
        assert!((p.cx_ind.unwrap() - r.cx_ind).abs() < 1e-4);
        assert!((p.cx_friction.unwrap() - r.cx_friction).abs() < 1e-4);
    }

    // 2. Verify compact res summary has header + 1 row per regime
    let res_text = format_res_summary(&run.regimes);
    assert_eq!(res_text.lines().count(), run.regimes.len() + 1);

    // 3. Verify AutoCAD DXF export contains expected 3DFACE entities (2x for suM=1 symmetry)
    let dxf = format_dxf(&run.mesh, true);
    let face_count = dxf.matches("3DFACE").count();
    let expected = run.mesh.panels.len() * 2 + run.mesh.wake_panels.len();
    assert_eq!(face_count, expected);
    assert!(dxf.contains("SECTION"));
    assert!(dxf.contains("EOF"));
}
