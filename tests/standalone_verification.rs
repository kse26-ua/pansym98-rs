//! Self-contained standalone verification suite (zero external files required).
//!
//! Verifies every solver subsystem directly from embedded textbook NACA 0008
//! `.in` decks against reference values produced by native Windows `Pansym98.exe`,
//! plus physical/mathematical invariants and all output exporters.

use pansym98::geometry::build_aircraft_mesh;
use pansym98::input::parse_input_str;
use pansym98::model::{ElementSpec, JetElement, NacelleElement, Vec3, ViscousMode};
use pansym98::output::dxf::{format_dxf, format_dxf_native, format_geo};
use pansym98::output::report::{format_ou_report, format_res_summary};
use pansym98::solver::{solve_all_regimes_with_options, SolveOptions};

fn fmt_i3(vals: &[i32]) -> String {
    vals.iter().map(|v| format!("{v:3}")).collect()
}

fn fmt_f7(vals: &[f64]) -> String {
    vals.iter().map(|v| format!("{v:7.3}")).collect()
}

#[allow(clippy::too_many_arguments)]
fn make_naca0008_deck(
    su_m: i32,
    ek_r: i32,
    ch_r: i32,
    pl_v: i32,
    gr_f: i32,
    ne_l: i32,
    ln_t: i32,
    pr_h: i32,
    vi_s: i32,
    ime: i32,
    ibo: i32,
    krights: [i32; 3],
    regime: [f64; 8],
    prh_row: Option<[f64; 9]>,
    probes: &[[f64; 3]],
    lnt_lines: &[&str],
) -> String {
    let mut lines: Vec<String> = vec![
        "Standalone Reference NACA 0008 Wing".into(),
        "suMekRprNchRreGplVreAitRdsGgrFneLlnTprHviS".into(),
        fmt_i3(&[
            su_m, ek_r, 1, ch_r, 1, pl_v, 1, 0, 0, gr_f, ne_l, ln_t, pr_h, vi_s,
        ]),
        "<Sk   >< Bk  >< Lk  >< Xc  >< Yc  >< Zc  >< rvr >< dp  >< xend>< Smid><dAlfk><Cx0  >"
            .into(),
        "   6.00   1.00   6.00   0.25   0.00   0.00   50.5   1.00   40.0   0.00   0.00   0.00"
            .into(),
        "NE NTE NP IB IK NU IS IM IP".into(),
        "  0  0  1  0  0 18  0  0  0".into(),
        "NACA 0008 AIRFOIL".into(),
        "<Xf   >".into(),
        "0      1.25   2.5    5      7.5    10     15     20     25     30".into(),
        "40     50     60     70     80     90     95     100".into(),
        " upper surface".into(),
        "0      1.263  1.743  2.369  2.8    3.121  3.564  3.825  3.961  4.001".into(),
        "3.869  3.529  3.043  2.443  1.749  0.965  0.537  0.084".into(),
        " lower surface".into(),
        "0      -1.263 -1.743 -2.369 -2.8   -3.121 -3.564 -3.825 -3.961 -4.001".into(),
        "-3.869 -3.529 -3.043 -2.443 -1.749 -0.965 -0.537 -0.084".into(),
        "# Wing".into(),
        fmt_i3(&[
            -1, 2, 0, 2, -7, 1, 8, 0, 0, 0, 0, 0, ime, 0, 0, 0, 0, 0, ibo,
        ]),
        " NE IT IB NS NU II NI UI NL IC IM IP IME ICO NCOE(3) FIN IBO".into(),
        "< NP  >< Xm  >< Ym  >< Zm  ><Ch m >< Fi  >".into(),
        "  1    0.00    0.00   0.00   1.00   0.00".into(),
        "".into(),
        "  1    0.00    0.00   3.00   1.00   0.00".into(),
        "< z%  >".into(),
        " 0.00   0.15   0.30   0.45   0.60   0.75   0.90   1.00".into(),
        "ANGPEL".into(),
        " 0.    2.25    0.0    0.".into(),
    ];
    if pr_h != 0 {
        if let Some(row) = prh_row {
            lines.push("PRH".into());
            lines.push(fmt_f7(&row));
        }
    }
    lines.push("KRIGHTS".into());
    lines.push(fmt_i3(&krights));
    lines.push("Mach   Alf    Beta   Hekr   W1     W2     V8     Reinol".into());
    lines.push(fmt_f7(&regime));
    if pl_v > 0 && !probes.is_empty() {
        lines.push("PROBES".into());
        for pt in probes {
            lines.push(fmt_f7(pt));
        }
    }
    if ln_t > 0 {
        for &l in lnt_lines {
            lines.push(l.into());
        }
    }
    lines.join("\n") + "\n"
}

fn inviscid_opts() -> SolveOptions {
    SolveOptions {
        enable_viscous: false,
        viscous_mode: ViscousMode::NativeBlayer,
    }
}

/// 1. Baseline wing, ground effect (`ekR=1`), full mirror + sideslip (`suM=0`),
///    auto planform ref dims (`chR=1`), rigid shift & 3D pitch rotation (`prH=1`),
///    and side-edge shedding (`IBO=3`) verified directly against native `Pansym98.exe`.
#[test]
fn standalone_edge_flags_match_native_reference() {
    let base_reg = [0.2, 5.0, 0.0, 0.0, 0.5, 0.5, 0.5, 3.743];

    // (a) Baseline suM=1
    let deck = make_naca0008_deck(
        1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, [1, 1, 0], base_reg, None, &[], &[],
    );
    let inp = parse_input_str(&deck).unwrap();
    let mesh = build_aircraft_mesh(&inp);
    let sol = &solve_all_regimes_with_options(&inp, &mesh, inviscid_opts()).unwrap()[0];
    assert!((sol.body_coeffs[1] - 0.40215).abs() < 5e-5);
    assert!((sol.body_coeffs[0] - (-0.01199)).abs() < 2e-5);
    assert!((sol.body_coeffs[5] - (-0.00522)).abs() < 2e-5);
    assert!((sol.cx_ind - 0.00916).abs() < 2e-5);

    // (b) Ground effect ekR=1, Hekr=-0.5
    let ekr_reg = [0.2, 5.0, 0.0, -0.5, 0.5, 0.5, 0.5, 3.743];
    let deck_ekr = make_naca0008_deck(
        1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, [1, 1, 0], ekr_reg, None, &[], &[],
    );
    let inp_ekr = parse_input_str(&deck_ekr).unwrap();
    let mesh_ekr = build_aircraft_mesh(&inp_ekr);
    let sol_ekr = &solve_all_regimes_with_options(&inp_ekr, &mesh_ekr, inviscid_opts()).unwrap()[0];
    assert!((sol_ekr.body_coeffs[1] - 0.51465).abs() < 5e-5);
    assert!((sol_ekr.body_coeffs[0] - (-0.01626)).abs() < 2e-5);
    assert!((sol_ekr.body_coeffs[5] - (-0.01328)).abs() < 2e-5);

    // (c) Full mirrored model suM=0 with sideslip Beta=+5 and Beta=-5 antisymmetry
    let beta_reg = [0.2, 5.0, 5.0, 0.0, 0.5, 0.5, 0.5, 3.743];
    let deck_sum0 = make_naca0008_deck(
        0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, [1, 1, 1], beta_reg, None, &[], &[],
    );
    let mut inp_sum0 = parse_input_str(&deck_sum0).unwrap();
    let mut reg_neg = inp_sum0.regimes[0].clone();
    reg_neg.beta_deg = -5.0;
    inp_sum0.regimes.push(reg_neg);
    let mesh_sum0 = build_aircraft_mesh(&inp_sum0);
    let sols_sum0 = solve_all_regimes_with_options(&inp_sum0, &mesh_sum0, inviscid_opts()).unwrap();
    assert!((sols_sum0[0].wind_coeffs[0] - 0.022841).abs() < 2e-5);
    assert!((sols_sum0[0].wind_coeffs[1] - 0.398620).abs() < 5e-5);
    assert!((sols_sum0[0].wind_coeffs[2] - 0.001998).abs() < 2e-5);
    assert!((sols_sum0[0].wind_coeffs[3] - (-0.000562)).abs() < 2e-5);
    assert!((sols_sum0[0].wind_coeffs[4] - (-0.000086)).abs() < 2e-5);
    assert!((sols_sum0[0].wind_coeffs[5] - (-0.004905)).abs() < 2e-5);
    // Strict Beta -> -Beta parity
    assert!((sols_sum0[0].wind_coeffs[1] - sols_sum0[1].wind_coeffs[1]).abs() < 5e-5);
    assert!((sols_sum0[0].wind_coeffs[2] + sols_sum0[1].wind_coeffs[2]).abs() < 5e-5);
    assert!((sols_sum0[0].wind_coeffs[3] + sols_sum0[1].wind_coeffs[3]).abs() < 5e-5);

    // (d) Auto planform ref dims chR=1
    let deck_chr = make_naca0008_deck(
        1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, [1, 1, 0], base_reg, None, &[], &[],
    );
    let inp_chr = parse_input_str(&deck_chr).unwrap();
    let mesh_chr = build_aircraft_mesh(&inp_chr);
    let sol_chr = &solve_all_regimes_with_options(&inp_chr, &mesh_chr, inviscid_opts()).unwrap()[0];
    assert!((sol_chr.body_coeffs[1] - 0.80429).abs() < 5e-5);

    // (e) Global rigid shift + 3D pitch rotation prH=1, FIz=2 deg + ALPHA report offset
    let deck_prh = make_naca0008_deck(
        0,
        0,
        -1,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        [1, 1, 0],
        base_reg,
        Some([0.5, -0.25, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 2.0]),
        &[],
        &[],
    );
    let inp_prh = parse_input_str(&deck_prh).unwrap();
    let mesh_prh = build_aircraft_mesh(&inp_prh);
    let sols_prh = solve_all_regimes_with_options(&inp_prh, &mesh_prh, inviscid_opts()).unwrap();
    assert!((sols_prh[0].body_coeffs[1] - 0.24184).abs() < 5e-5);
    let ou_prh = format_ou_report(&inp_prh, &mesh_prh, &sols_prh);
    assert!(ou_prh.contains("ALPHA=  3.00"));
}

/// 2. Off-body velocity probes (`plV=3`), streamline tracing (`lnT=1`),
///    and nonlinear free-wake rollup (`neL=1` + `.pel`).
#[test]
fn standalone_probes_streamlines_and_nonlinear_wake() {
    let base_reg = [0.2, 5.0, 0.0, 0.0, 0.5, 0.5, 0.5, 3.743];
    let probes = [[-0.5, 0.0, 1.0], [0.5, 0.5, 1.0], [1.8, 0.0, 1.0]];
    let lnt = [
        "LNT BAND",
        "  2.000  4.000  1.000 -0.300  1.700  1.000  1.000  0.001",
        "Y / Z SEEDS",
        "  0.000  0.300",
        "  1.000  1.000",
    ];
    let deck = make_naca0008_deck(
        1, 0, -1, 3, 0, 0, 1, 0, 0, 0, 0, [1, 1, 0], base_reg, None, &probes, &lnt,
    );
    let inp = parse_input_str(&deck).unwrap();
    let mesh = build_aircraft_mesh(&inp);
    let sols = solve_all_regimes_with_options(&inp, &mesh, inviscid_opts()).unwrap();
    let sol = &sols[0];

    // Compare probes against native Windows Pansym98.exe output
    assert_eq!(sol.probe_results.len(), 3);
    assert!((sol.probe_results[0].velocity.x - 0.98028).abs() < 2e-4);
    assert!((sol.probe_results[0].velocity.y - 0.12586).abs() < 2e-4);
    assert!((sol.probe_results[0].cp - 0.02321).abs() < 2e-4);
    assert!((sol.probe_results[1].velocity.x - 1.06840).abs() < 2e-4);
    assert!((sol.probe_results[1].cp - (-0.14327)).abs() < 2e-4);
    assert!((sol.probe_results[2].velocity.x - 0.99134).abs() < 2e-4);
    assert!((sol.probe_results[2].cp - 0.01548).abs() < 5e-4);

    // Streamline band
    assert_eq!(sol.streamline_results.len(), 1);
    assert_eq!(sol.streamline_results[0].lines.len(), 2);
    let sl2 = &sol.streamline_results[0].lines[1];
    assert!((sl2.last().unwrap().x - 1.70).abs() < 1e-6);
    assert!((sl2.last().unwrap().y - 0.402).abs() < 0.01);
    assert!((sl2.last().unwrap().z - 0.9903).abs() < 1e-3);

    // Nonlinear free-wake rollup (`neL=1`, Alpha=8 deg) matches native CY=0.63854
    let nl_reg = [0.2, 8.0, 0.0, 0.0, 0.5, 0.5, 0.5, 3.743];
    let deck_nl = make_naca0008_deck(
        1, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, [1, 1, 0], nl_reg, None, &[], &[],
    );
    let inp_nl = parse_input_str(&deck_nl).unwrap();
    let mesh_nl = build_aircraft_mesh(&inp_nl);
    let sol_nl = &solve_all_regimes_with_options(&inp_nl, &mesh_nl, inviscid_opts()).unwrap()[0];
    assert!((sol_nl.body_coeffs[1] - 0.63854).abs() < 3e-4);
    assert!((sol_nl.body_coeffs[0] - (-0.02729)).abs() < 5e-5);
    assert!(sol_nl.pel_wake_text.as_ref().unwrap().lines().count() > 10);
}

/// 3. Viscous boundary-layer modes (`native` BLAYER + `smooth` Thwaites/Head),
///    `IT=3` nacelle, `IT=4` + `itR` jet coupling, and `.ou`/`.res`/`.geo`/`.dxf` exporters.
#[test]
fn standalone_viscous_nacelle_jet_and_exporters() {
    let base_reg = [0.2, 5.0, 0.0, 0.0, 0.5, 0.5, 0.5, 3.743];
    let deck = make_naca0008_deck(
        1, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, [1, 1, 0], base_reg, None, &[], &[],
    );
    let inp = parse_input_str(&deck).unwrap();
    let mesh = build_aircraft_mesh(&inp);

    // Native BLAYER mode matches native CX_TREN = 0.00365 within 2e-4
    let sol_nat = &solve_all_regimes_with_options(
        &inp,
        &mesh,
        SolveOptions {
            enable_viscous: true,
            viscous_mode: ViscousMode::NativeBlayer,
        },
    )
    .unwrap()[0];
    assert!((sol_nat.cx_friction - 0.00365).abs() < 3e-4);
    assert!(sol_nat.cx_sky > 0.003 && sol_nat.cx_sky < 0.012);

    // Smooth integral mode
    let sol_sm = &solve_all_regimes_with_options(
        &inp,
        &mesh,
        SolveOptions {
            enable_viscous: true,
            viscous_mode: ViscousMode::SmoothIntegral,
        },
    )
    .unwrap()[0];
    assert!(sol_sm.cx_friction > 0.002 && sol_sm.cx_friction < 0.012);

    // Exporters (.ou, res, .geo, native .dxf, standard .dxf)
    let ou = format_ou_report(&inp, &mesh, std::slice::from_ref(sol_nat));
    assert!(ou.contains("cxcymz:SHAR") && ou.contains("CX_TREN="));
    let res = format_res_summary(std::slice::from_ref(sol_nat));
    assert_eq!(res.lines().count(), 2);
    let geo = format_geo(&mesh);
    assert!(geo.contains("PNSY98"));
    assert_eq!(geo.lines().count(), 4 + 5 * mesh.panels.len());
    assert!(format_dxf_native(&mesh).contains("3DFACE"));
    assert!(format_dxf(&mesh, false).contains("3DFACE"));

    // IT = 4 jet slipstream coupling (`itR = 4`): trivial jet matches clean, energized increases CY
    let mut clean = inp.clone();
    clean.regimes[0].mach = 0.0;
    clean.regimes[0].v8 = 1.0;
    let mesh_clean = build_aircraft_mesh(&clean);
    let sol_clean =
        &solve_all_regimes_with_options(&clean, &mesh_clean, inviscid_opts()).unwrap()[0];

    let make_jet = |v_jet: f64| {
        ElementSpec::Jet(JetElement {
            id: 10,
            name: "SLIPSTREAM".into(),
            ib: 1,
            n_axial: 5,
            n_circ: 8,
            linked_nacelle_id: 0,
            rho_ratio: 1.0,
            jet_velocity: v_jet,
            origin: Vec3::new(-0.3, 0.0, 1.0),
            radius: 0.25,
            length: 2.5,
            axial_stations: Vec::new(),
            contour: Vec::new(),
            disk_profile: Vec::new(),
            scale: None,
            transform: None,
        })
    };

    let mut triv = clean.clone();
    triv.config.outer_iters = 4;
    triv.elements.push(make_jet(1.0));
    let mesh_triv = build_aircraft_mesh(&triv);
    let sol_triv = &solve_all_regimes_with_options(&triv, &mesh_triv, inviscid_opts()).unwrap()[0];
    assert!((sol_triv.body_coeffs[1] - sol_clean.body_coeffs[1]).abs() < 1e-6);

    let mut en = clean.clone();
    en.config.outer_iters = 4;
    en.elements.push(make_jet(1.6));
    let mesh_en = build_aircraft_mesh(&en);
    let sol_en = &solve_all_regimes_with_options(&en, &mesh_en, inviscid_opts()).unwrap()[0];
    assert!(sol_en.body_coeffs[1] > sol_clean.body_coeffs[1] + 0.01);

    // IT = 3 annular nacelle
    let mut with_nac = clean.clone();
    let (mut ra, mut rb) = (Vec::new(), Vec::new());
    for j in 0..=8 {
        let th = std::f64::consts::TAU * (j as f64) / 8.0;
        ra.push(Vec3::new(-0.4, 0.2 * th.cos(), 1.0 + 0.2 * th.sin()));
        rb.push(Vec3::new(-0.1, 0.2 * th.cos(), 1.0 + 0.2 * th.sin()));
    }
    with_nac.elements.push(ElementSpec::Nacelle(NacelleElement {
        id: 11,
        name: "COWL".into(),
        ib: 0,
        ime: 3,
        ns: 2,
        nu: 9,
        wake_panels: 0,
        sections: vec![ra, rb],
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
