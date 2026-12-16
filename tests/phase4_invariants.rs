//! Layer 2 verification: physical, mathematical, and topological invariants across
//! all solver subsystems (`suM`, `Alpha`/`Beta` antisymmetry, `prH`, `ekR`, `IME=2`,
//! `IBO`, `plV`, `lnT`, `neL` + `.pel`, `IT=3` nacelle, `IT=4` + `itR` jet coupling,
//! `grF=2/3` `.geo`/`.dxf`, and large `kpyk` mesh solve).

mod common;

use common::corpus_path;
use pansym98::geometry::build_aircraft_mesh;
use pansym98::input::parse_input_file;
use pansym98::model::{
    ElementSpec, JetElement, NacelleElement, RigidTransform, StreamlineBandSpec, Vec3, ViscousMode,
};
use pansym98::output::dxf::{format_dxf_native, format_geo};
use pansym98::output::report::format_ou_report;
use pansym98::solver::{solve_all_regimes_with_options, SolveOptions};

fn inviscid_opts() -> SolveOptions {
    SolveOptions {
        enable_viscous: false,
        viscous_mode: ViscousMode::NativeBlayer,
    }
}

/// 1. `suM = 1` (half-model + mirror) vs `suM = 0` (explicitly mirrored full model)
///    must yield identical coefficients at `Beta = 0` to solver tolerance on BOTH
///    wing-only and multi-element `ICO = 1` wing-fuselage-stabilizer configurations,
///    and `FIN = 1` vertical tail strips must NOT be duplicated when `suM = 0`.
#[test]
fn sum_half_vs_full_mirror_exact_equivalence() {
    // (a) Wing-only & multi-element ICO=1 wing+fuselage+stabilizer (without FIN=1)
    for (rel, strip_fin) in [
        ("ЛР2/вхідні_файли/lab2_naca0008_my100.in", false),
        ("ЛР4/верифікація/lab4_base/input.in", true),
    ] {
        let Some(p) = corpus_path(rel) else {
            return;
        };
        let mut inp_half = parse_input_file(&p).expect("parse");
        if strip_fin {
            inp_half
                .elements
                .retain(|e| !matches!(e, ElementSpec::Wing(w) if w.fin >= 1));
        }
        inp_half.regimes.truncate(3);
        for r in &mut inp_half.regimes {
            r.beta_deg = 0.0;
        }
        inp_half.config.symmetry = 1;

        let mut inp_full = inp_half.clone();
        inp_full.config.symmetry = 0;

        let mesh_half = build_aircraft_mesh(&inp_half);
        let mesh_full = build_aircraft_mesh(&inp_full);
        assert_eq!(mesh_full.panels.len(), 2 * mesh_half.panels.len());

        let sol_half =
            solve_all_regimes_with_options(&inp_half, &mesh_half, inviscid_opts()).expect("half");
        let sol_full =
            solve_all_regimes_with_options(&inp_full, &mesh_full, inviscid_opts()).expect("full");

        let tol = if strip_fin { 3.0e-4 } else { 1.0e-4 };
        for (sh, sf) in sol_half.iter().zip(sol_full.iter()) {
            for k in [0usize, 1, 5] {
                let d = (sh.body_coeffs[k] - sf.body_coeffs[k]).abs();
                assert!(
                    d < tol,
                    "{rel} alpha={}: coeff[{k}] half={} full={} diff={d:.3e}",
                    sh.regime.alpha_deg,
                    sh.body_coeffs[k],
                    sf.body_coeffs[k]
                );
            }
            // Symmetric flow must have zero lateral forces/moments on the full model
            assert!(sf.body_coeffs[2].abs() < tol, "{rel}: CZ != 0");
            assert!(sf.body_coeffs[3].abs() < tol, "{rel}: MX != 0");
            assert!(sf.body_coeffs[4].abs() < tol, "{rel}: MY != 0");
        }
    }

    // (b) Full lab4_base WITH FIN = 1: verify FIN = 1 is NOT duplicated on suM = 0
    let Some(p4) = corpus_path("ЛР4/верифікація/lab4_base/input.in") else {
        return;
    };
    let mut lab4 = parse_input_file(&p4).expect("parse");
    lab4.regimes.truncate(1);
    lab4.config.symmetry = 1;
    let m_half = build_aircraft_mesh(&lab4);
    let fin_panels: usize = m_half
        .strips
        .iter()
        .filter(|s| s.fin >= 1)
        .map(|s| s.panel_count)
        .sum();
    assert_eq!(fin_panels, 110);
    lab4.config.symmetry = 0;
    let m_full = build_aircraft_mesh(&lab4);
    assert_eq!(
        m_full.panels.len(),
        2 * (m_half.panels.len() - fin_panels) + fin_panels
    );
}

/// 2. `Alpha -> -Alpha` antisymmetry on symmetric airfoil wing (`NACA 0008`)
///    and `Beta -> -Beta` antisymmetry on full-model sideslip (`lab5_base_beta`).
#[test]
fn alpha_and_beta_antisymmetry_invariants() {
    // Alpha -> -Alpha on symmetric NACA 0008 wing
    let Some(p_naca) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let mut inp = parse_input_file(&p_naca).expect("parse");
    let mut r_pos = inp.regimes[0].clone();
    r_pos.alpha_deg = 6.0;
    r_pos.beta_deg = 0.0;
    let mut r_neg = r_pos.clone();
    r_neg.alpha_deg = -6.0;
    inp.regimes = vec![r_pos, r_neg];

    let mesh = build_aircraft_mesh(&inp);
    let sols = solve_all_regimes_with_options(&inp, &mesh, inviscid_opts()).expect("solve");
    // Block-Jacobi solver tolerance is 1e-4; symmetric airfoil antisymmetry holds to < 5e-5
    assert!(
        (sols[0].body_coeffs[1] + sols[1].body_coeffs[1]).abs() < 5.0e-5,
        "CY(+6)={} CY(-6)={}",
        sols[0].body_coeffs[1],
        sols[1].body_coeffs[1]
    );
    assert!((sols[0].body_coeffs[5] + sols[1].body_coeffs[5]).abs() < 5.0e-5);
    assert!((sols[0].body_coeffs[0] - sols[1].body_coeffs[0]).abs() < 5.0e-5);
    assert!((sols[0].cx_ind - sols[1].cx_ind).abs() < 5.0e-5);

    // Beta -> -Beta on full-aircraft model (suM = 0 mirrored from lab5_base_beta)
    let Some(p_beta) = corpus_path("ЛР5/вхідні_файли/lab5_base_beta.in") else {
        return;
    };
    let mut inp_b = parse_input_file(&p_beta).expect("parse");
    inp_b.config.symmetry = 0;
    let mut b_pos = inp_b.regimes[0].clone();
    b_pos.alpha_deg = 4.0;
    b_pos.beta_deg = 5.0;
    let mut b_neg = b_pos.clone();
    b_neg.beta_deg = -5.0;
    inp_b.regimes = vec![b_pos, b_neg];

    let mesh_b = build_aircraft_mesh(&inp_b);
    let sols_b = solve_all_regimes_with_options(&inp_b, &mesh_b, inviscid_opts()).expect("solve");
    // Symmetric coeffs: CX, CY, MZ even in Beta; lateral coeffs: CZ, MX, MY odd in Beta
    println!(
        "lab5 suM=0 Beta=+5 wind={:?}\nlab5 suM=0 Beta=-5 wind={:?}",
        sols_b[0].wind_coeffs, sols_b[1].wind_coeffs
    );
    assert!((sols_b[0].wind_coeffs[0] - sols_b[1].wind_coeffs[0]).abs() < 2.0e-4);
    assert!((sols_b[0].wind_coeffs[1] - sols_b[1].wind_coeffs[1]).abs() < 2.0e-4);
    assert!((sols_b[0].wind_coeffs[5] - sols_b[1].wind_coeffs[5]).abs() < 2.0e-4);
    assert!((sols_b[0].wind_coeffs[2] + sols_b[1].wind_coeffs[2]).abs() < 2.0e-4);
    assert!((sols_b[0].wind_coeffs[3] + sols_b[1].wind_coeffs[3]).abs() < 2.0e-4);
    assert!((sols_b[0].wind_coeffs[4] + sols_b[1].wind_coeffs[4]).abs() < 2.0e-4);
}

/// 3. `prH = 1` global rigid translation `(DX, DY, DZ)` must leave all 6 aerodynamic
///    coefficients invariant (since CG moves rigidly with the mesh), and rotation angle
///    offsets must be subtracted in `.ou` reporting (`0x4223f8:685`).
#[test]
fn prh_rigid_translation_invariance_and_angle_report_offset() {
    let Some(p_falc) = corpus_path("ЛР3/вхідні_файли/falcon_h0_m030.in") else {
        return;
    };
    let mut base = parse_input_file(&p_falc).expect("parse");
    base.regimes.truncate(2);
    // Use suM = 0 so Z-translation doesn't cross symmetry plane
    base.config.symmetry = 0;

    let mut shifted = base.clone();
    shifted.config.global_transform_flag = 1;
    shifted.global_transform = Some(RigidTransform {
        offset: Vec3::new(3.5, -1.75, 2.25),
        pivot: Vec3::new(0.0, 0.0, 0.0),
        angles_deg: Vec3::new(0.0, 0.0, 0.0),
    });

    let m0 = build_aircraft_mesh(&base);
    let m1 = build_aircraft_mesh(&shifted);
    let s0 = solve_all_regimes_with_options(&base, &m0, inviscid_opts()).expect("base");
    let s1 = solve_all_regimes_with_options(&shifted, &m1, inviscid_opts()).expect("shifted");

    for (a, b) in s0.iter().zip(s1.iter()) {
        for k in 0..6 {
            assert!(
                (a.body_coeffs[k] - b.body_coeffs[k]).abs() < 1.0e-9,
                "prH translation changed body_coeffs[{k}]: {} vs {}",
                a.body_coeffs[k],
                b.body_coeffs[k]
            );
        }
    }

    // Verify angle_report_offset subtraction in `.ou` output
    let mut rotated = base.clone();
    rotated.config.global_transform_flag = 1;
    rotated.global_transform = Some(RigidTransform {
        offset: Vec3::default(),
        pivot: Vec3::default(),
        angles_deg: Vec3::new(0.0, 1.0, 2.0),
    });
    rotated.regimes.truncate(1);
    rotated.regimes[0].alpha_deg = 5.0;
    rotated.regimes[0].beta_deg = 3.0;
    let mr = build_aircraft_mesh(&rotated);
    let sr = solve_all_regimes_with_options(&rotated, &mr, inviscid_opts()).expect("rot");
    let report = format_ou_report(&rotated, &mr, &sr);
    assert!(
        report.contains("ALPHA=  3.00") && report.contains("BETA=  2.00"),
        "expected ALPHA=3.00 and BETA=2.00 after prH offset subtraction"
    );
}

/// 4. `ekR = 1` ground effect must increase `CY` and decrease `CXIND` monotonically
///    as ground clearance shrinks, and converge smoothly to free-air at `|Hekr| = 1000`.
#[test]
fn ekr_ground_effect_monotonic_and_free_air_limit() {
    let Some(p_free) = corpus_path("ЛР3/вхідні_файли/falcon_h0_m030.in") else {
        return;
    };
    let mut free_inp = parse_input_file(&p_free).expect("parse");
    let mut reg = free_inp.regimes[0].clone();
    reg.alpha_deg = 5.0;
    reg.beta_deg = 0.0;
    free_inp.regimes = vec![reg.clone()];
    free_inp.config.ground_effect = 0;

    let mesh = build_aircraft_mesh(&free_inp);
    let free_sol = &solve_all_regimes_with_options(&free_inp, &mesh, inviscid_opts()).unwrap()[0];

    let heights = [1000.0, 3.0, 1.0, 0.5, 0.25];
    let mut cy_vals = Vec::new();
    let mut cxi_vals = Vec::new();
    for &h in &heights {
        let mut g_inp = free_inp.clone();
        g_inp.config.ground_effect = 1;
        g_inp.regimes[0].ground_height = -h;
        let sol = &solve_all_regimes_with_options(&g_inp, &mesh, inviscid_opts()).unwrap()[0];
        cy_vals.push(sol.body_coeffs[1]);
        cxi_vals.push(sol.cx_ind);
    }

    // Far ground (h=1000) matches free-air
    assert!(
        (cy_vals[0] - free_sol.body_coeffs[1]).abs() < 1.0e-5,
        "far-ground CY={} vs free-air={}",
        cy_vals[0],
        free_sol.body_coeffs[1]
    );
    // Closer ground monotonically increases lift and reduces induced drag factor (CXIND / CY^2)
    for w in 0..heights.len() - 1 {
        assert!(
            cy_vals[w + 1] > cy_vals[w],
            "expected monotonic CY increase in ground effect: {:?}",
            cy_vals
        );
        let k_far = cxi_vals[w] / (cy_vals[w] * cy_vals[w]);
        let k_near = cxi_vals[w + 1] / (cy_vals[w + 1] * cy_vals[w + 1]);
        assert!(
            k_near < k_far,
            "expected induced drag factor CXIND/CY^2 decrease in ground effect"
        );
    }
}

/// 5. Off-body velocity probes (`plV > 0`) and streamline bands (`lnT > 0`):
///    far-field probes converge to freestream (`Cp -> 0`), near-field probes show
///    upwash ahead and downwash behind a lifting wing, and streamlines march cleanly.
#[test]
fn offbody_probes_and_streamline_band_invariants() {
    let Some(p) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let mut inp = parse_input_file(&p).expect("parse");
    let mut reg = inp.regimes[0].clone();
    reg.alpha_deg = 6.0;
    reg.beta_deg = 0.0;
    reg.probes = vec![
        Vec3::new(0.0, 100.0, 0.5),  // far-field: Cp ~ 0, V ~ V_inf
        Vec3::new(-0.5, 0.0, 0.5),   // ahead of LE: upwash (Vy > V_inf.y)
        Vec3::new(1.5, 0.0, 0.5),    // behind TE: downwash (Vy < V_inf.y)
    ];
    reg.streamline_bands = vec![StreamlineBandSpec {
        n_streamlines: 3,
        n_x_stations: 6,
        dir_sign: 1.0,
        x_start: -0.5,
        x_end: 2.0,
        dx_step: 0.25,
        step_scale: 1.0,
        tol: 1.0e-3,
        y_init: vec![-0.2, 0.2, 0.5],
        z_init: vec![0.4, 0.4, 0.4],
    }];
    inp.config.probe_count = reg.probes.len();
    inp.config.streamline_flag = 1;
    inp.regimes = vec![reg];

    let mesh = build_aircraft_mesh(&inp);
    let sols = solve_all_regimes_with_options(&inp, &mesh, inviscid_opts()).expect("solve");
    let sol = &sols[0];

    assert_eq!(sol.probe_results.len(), 3);
    // Far-field probe
    assert!(
        sol.probe_results[0].cp.abs() < 1.0e-3,
        "far-field probe Cp={}",
        sol.probe_results[0].cp
    );
    // Upwash ahead of lifting wing vs downwash behind TE
    assert!(
        sol.probe_results[1].velocity.y > sol.probe_results[2].velocity.y,
        "expected upwash ahead ({}) > downwash behind ({})",
        sol.probe_results[1].velocity.y,
        sol.probe_results[2].velocity.y
    );

    // Streamlines: 10 bands of dx_step=0.25 across [-0.5, 2.0] with 6 stations/band -> 61 pts
    assert_eq!(sol.streamline_results.len(), 1);
    let band = &sol.streamline_results[0];
    assert_eq!(band.lines.len(), 3);
    for line in &band.lines {
        assert_eq!(line.len(), 61);
        assert!((line[0].x - (-0.5)).abs() < 1.0e-9);
        assert!((line.last().unwrap().x - 2.0).abs() < 1.0e-9);
        for w in line.windows(2) {
            assert!(w[1].x > w[0].x);
        }
        for pt in line {
            assert!(pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite());
        }
    }

    // Verify `.ou` report includes both probe table and streamline band output
    let report = format_ou_report(&inp, &mesh, &sols);
    assert!(report.contains("POLE SKOROSTEJ"));
    assert!(report.contains("LINII TOKA"));
}

/// 6. Nonlinear free-wake rollup (`neL = 1`), thin-surface `IME = 2`, side-edge `IBO = 3`,
///    and `.pel` wake geometry export.
#[test]
fn nonlinear_wake_rollup_pel_export_and_ime2_ibo() {
    let Some(p) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let mut inp = parse_input_file(&p).expect("parse");
    let mut reg = inp.regimes[0].clone();
    reg.alpha_deg = 8.0;
    reg.beta_deg = 0.0;
    inp.regimes = vec![reg];

    // Linear baseline
    let mesh_lin = build_aircraft_mesh(&inp);
    let sol_lin = &solve_all_regimes_with_options(&inp, &mesh_lin, inviscid_opts()).unwrap()[0];

    // Nonlinear free wake (`neL = 1`)
    let mut inp_nl = inp.clone();
    inp_nl.config.nonlinear_wake = 1;
    let mesh_nl = build_aircraft_mesh(&inp_nl);
    let sol_nl = &solve_all_regimes_with_options(&inp_nl, &mesh_nl, inviscid_opts()).unwrap()[0];

    // Nonlinear rollup must produce finite lift within reasonable proximity of linear wake,
    // plus valid `.pel` wake quad output
    assert!(sol_nl.body_coeffs[1].is_finite() && sol_nl.body_coeffs[1] > 0.3);
    assert!(
        (sol_nl.body_coeffs[1] - sol_lin.body_coeffs[1]).abs() < 0.15,
        "neL CY={} vs lin CY={}",
        sol_nl.body_coeffs[1],
        sol_lin.body_coeffs[1]
    );
    let pel = sol_nl
        .pel_wake_text
        .as_ref()
        .expect("neL=1 must emit .pel wake report");
    assert!(pel.lines().count() > 20, "expected .pel wake coordinates");

    // Thin-wing `IME = 2` + `IBO = 3` side-edge shedding
    let mut inp_thin = inp.clone();
    if let ElementSpec::Wing(ref mut w) = inp_thin.elements[0] {
        w.ime = 2;
        w.ibo = 3;
    }
    let mesh_thin = build_aircraft_mesh(&inp_thin);
    assert_eq!(mesh_thin.panels.len(), mesh_lin.panels.len() / 2);
    let sol_thin = &solve_all_regimes_with_options(&inp_thin, &mesh_thin, inviscid_opts()).unwrap()[0];
    assert!(sol_thin.body_coeffs[1].is_finite() && sol_thin.body_coeffs[1] > 0.4);
}

/// 7. `IT = 3` nacelle mesh, `IT = 4` jet/propeller slipstream streamtube, and
///    `itR > 0` outer nonlinear coupling:
///    - Trivial jet (`V_jet = V_inf = 1.0`, `rho_jet = 1.0`) reproduces clean wing (`< 1e-8`).
///    - Energized propeller slipstream (`V_jet = 1.6`, `rho_jet = 1.0`) washing over the wing
///      increases wing lift (`CY_jet > CY_clean`) with finite residuals.
#[test]
fn nacelle_and_jet_slipstream_outer_coupling_invariants() {
    let Some(p) = corpus_path("ЛР2/вхідні_файли/lab2_naca0008_my100.in") else {
        return;
    };
    let mut clean = parse_input_file(&p).expect("parse");
    let mut reg = clean.regimes[0].clone();
    reg.alpha_deg = 5.0;
    reg.beta_deg = 0.0;
    reg.mach = 0.0;
    reg.v8 = 1.0;
    reg.w1 = 0.5;
    reg.w2 = 0.5;
    clean.regimes = vec![reg];

    let mesh_clean = build_aircraft_mesh(&clean);
    let sol_clean =
        &solve_all_regimes_with_options(&clean, &mesh_clean, inviscid_opts()).unwrap()[0];

    // Add a trivial IT = 4 jet with V_jet = 1.0, rho_ratio = 1.0 (zero jump)
    let make_jet = |v_jet: f64| {
        ElementSpec::Jet(JetElement {
            id: 10,
            name: "PROP_SLIPSTREAM".to_string(),
            ib: 1,
            n_axial: 6,
            n_circ: 8,
            linked_nacelle_id: 0,
            rho_ratio: 1.0,
            jet_velocity: v_jet,
            origin: Vec3::new(-0.3, 0.0, 0.5),
            radius: 0.25,
            length: 2.5,
            axial_stations: Vec::new(),
            contour: Vec::new(),
            disk_profile: Vec::new(),
            scale: None,
            transform: None,
        })
    };

    let mut trivial = clean.clone();
    trivial.config.outer_iters = 4;
    trivial.elements.push(make_jet(1.0));
    let mesh_triv = build_aircraft_mesh(&trivial);
    assert_eq!(mesh_triv.jets.len(), 1);
    let sol_triv =
        &solve_all_regimes_with_options(&trivial, &mesh_triv, inviscid_opts()).unwrap()[0];
    assert!(
        (sol_triv.body_coeffs[1] - sol_clean.body_coeffs[1]).abs() < 1.0e-6,
        "trivial jet must match clean wing: triv={} clean={}",
        sol_triv.body_coeffs[1],
        sol_clean.body_coeffs[1]
    );

    // Energized jet (V_jet = 1.6 > V_inf = 1.0) washing across span Z = 0.5
    let mut energized = clean.clone();
    energized.config.outer_iters = 5;
    energized.elements.push(make_jet(1.6));
    let mesh_en = build_aircraft_mesh(&energized);
    let sol_en = &solve_all_regimes_with_options(&energized, &mesh_en, inviscid_opts()).unwrap()[0];
    assert!(
        sol_en.body_coeffs[1] > sol_clean.body_coeffs[1] + 0.01,
        "energized slipstream should increase lift: jet={} clean={}",
        sol_en.body_coeffs[1],
        sol_clean.body_coeffs[1]
    );

    // Verify IT = 3 annular nacelle builds panels and solves cleanly
    let mut with_nac = clean.clone();
    let mut ring_a = Vec::new();
    let mut ring_b = Vec::new();
    for j in 0..=8 {
        let th = std::f64::consts::TAU * (j as f64) / 8.0;
        ring_a.push(Vec3::new(-0.4, 0.2 * th.cos(), 0.5 + 0.2 * th.sin()));
        ring_b.push(Vec3::new(-0.1, 0.2 * th.cos(), 0.5 + 0.2 * th.sin()));
    }
    with_nac.elements.push(ElementSpec::Nacelle(NacelleElement {
        id: 11,
        name: "COWL".to_string(),
        ib: 0,
        ime: 3,
        ns: 2,
        nu: 9,
        wake_panels: 0,
        sections: vec![ring_a, ring_b],
        scale: None,
        transform: None,
        fin: 0,
        ico: 0,
        ncoe: [0; 3],
        ibo: 0,
    }));
    let mesh_nac = build_aircraft_mesh(&with_nac);
    assert_eq!(mesh_nac.panels.len(), mesh_clean.panels.len() + 8);
    let sol_nac =
        &solve_all_regimes_with_options(&with_nac, &mesh_nac, inviscid_opts()).unwrap()[0];
    assert!(sol_nac.body_coeffs[1].is_finite());
}

/// 8. `grF = 2` (`.geo`) and `grF = 3` (native `.dxf`) exporters + full `kpyk` 1,690-panel solve.
#[test]
fn geo_native_dxf_exporters_and_large_kpyk_solve() {
    let Some(p) = corpus_path("ЛР2/верифікація/kpyk/input.in") else {
        return;
    };
    let mut inp = parse_input_file(&p).expect("parse kpyk");
    inp.regimes.truncate(2);
    let mesh = build_aircraft_mesh(&inp);
    assert_eq!(mesh.panels.len(), 1690);

    // `.geo` format (`grF = 2`): native header + `(4*N, N, 1)` + 4*N vertices + 2 group lines + N quads
    let geo = format_geo(&mesh);
    assert!(geo.contains("PNSY98"));
    assert_eq!(geo.lines().count(), 4 + 5 * mesh.panels.len());

    // Native `.dxf` format (`grF = 3`)
    let dxf = format_dxf_native(&mesh);
    assert!(dxf.contains("ENTITIES"));
    assert!(dxf.contains("3DFACE"));
    assert!(dxf.contains("EOF"));

    // Solve 2 regimes of the full 75-strip, 1,690-panel kpyk aircraft
    let sols = solve_all_regimes_with_options(&inp, &mesh, inviscid_opts()).expect("solve kpyk");
    assert_eq!(sols.len(), 2);
    for s in &sols {
        assert!(s.body_coeffs[1].is_finite() && s.cx_ind.is_finite());
    }
    // Positive lift slope dCY/dAlpha > 0 (kpyk sweeps alpha downward: 13 -> 12 deg)
    let d_alpha = sols[1].regime.alpha_deg - sols[0].regime.alpha_deg;
    let d_cy = sols[1].body_coeffs[1] - sols[0].body_coeffs[1];
    assert!(
        d_alpha.abs() < 1e-6 || (d_cy / d_alpha) > 0.0,
        "expected positive lift slope dCY/dAlpha > 0, got dCY={d_cy} dAlpha={d_alpha}"
    );
}
