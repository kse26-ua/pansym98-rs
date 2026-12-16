//! Phase 1 differential verification: `.in` parsing and 3D panel geometry
//! checked directly against archived native `Pansym98.exe` `.ou` outputs.

mod common;

use common::corpus_path;
use pansym98::geometry::build_aircraft_mesh;
use pansym98::input::parse_input_file;

#[test]
fn parse_and_mesh_lab2_naca0008_matches_native_geometry() {
    let Some(in_path) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let Some(ou_path) = corpus_path("ЛР2/результати/ou/lab2_naca0008_my100.ou") else {
        return;
    };

    let parsed = parse_input_file(&in_path).expect("failed to parse lab2_naca0008_my100.in");
    let mesh = build_aircraft_mesh(&parsed);

    let oracle = common::parse_ou_file(&ou_path);
    assert!(!oracle.is_empty(), "expected regimes in native .ou");
    let reg0 = &oracle[0];

    assert_eq!(
        mesh.strips.len(),
        reg0.blocks.len(),
        "strip count mismatch"
    );

    let mut max_area_err = 0.0_f64;
    let mut max_coord_err = 0.0_f64;
    for (st, ob) in mesh.strips.iter().zip(reg0.blocks.iter()) {
        assert_eq!(st.panel_count, ob.panels.len(), "panel count mismatch in strip {}", st.id);
        let area_err = (st.strip_area - ob.area).abs() / ob.area.max(1e-9);
        max_area_err = max_area_err.max(area_err);
        for (k, op) in ob.panels.iter().enumerate() {
            let p = &mesh.panels[st.panel_start + k];
            let dx = (p.centroid.x - op.x).abs();
            let dy = (p.centroid.y - op.y).abs();
            let dz = (p.centroid.z - op.z).abs();
            max_coord_err = max_coord_err.max(dx).max(dy).max(dz);
        }
    }

    eprintln!(
        "lab2_naca0008_my100 geometry: strips={}, panels={}, max_area_rel_err={:.3e}, max_coord_abs_err={:.3e}",
        mesh.strips.len(),
        mesh.panels.len(),
        max_area_err,
        max_coord_err
    );
    assert!(
        max_area_err < 1e-3,
        "strip area relative error too high: {}",
        max_area_err
    );
    assert!(
        max_coord_err < 1e-3,
        "collocation point error too high: {}",
        max_coord_err
    );
}

#[test]
fn parse_and_mesh_multi_element_kpyk_and_falcon() {
    let cases = [
        "ЛР2/верифікація/kpyk/input.in",
        "ЛР3/вхідні_файли/falcon_h0_m030.in",
        "ЛР4/верифікація/lab4_base/input.in",
    ];
    for rel in cases {
        let Some(p) = corpus_path(rel) else {
            return;
        };
        let parsed = parse_input_file(&p).unwrap_or_else(|e| panic!("failed to parse {}: {}", rel, e));
        let mesh = build_aircraft_mesh(&parsed);
        assert!(!mesh.panels.is_empty(), "empty mesh for {}", rel);
        eprintln!(
            "parsed & meshed {}: strips={}, panels={}, regimes={}",
            rel,
            mesh.strips.len(),
            mesh.panels.len(),
            parsed.regimes.len()
        );
    }
}
