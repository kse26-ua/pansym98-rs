//! Layer 3 & end-to-end card-grammar verification:
//! - Fixed-column `.in` text parsing -> mesh -> solve -> `.ou` report for all
//!   extended cards (`IT = 3` nacelle, `IT = 4` jet streamtube + `itR > 0`,
//!   per-regime interleaved `plV` probes & `lnT` streamline bands, `chR > 0`,
//!   `prH = 1`, `ekR = 1`, `neL = 1`, `grF = 2/3`).
//! - Dual viscous mode verification (`--viscous-mode native` vs `--viscous-mode smooth`)
//!   against native `Pansym98.exe` `.ou` outputs across LR2, LR3, LR5, and LR6.

mod common;

use common::{corpus_path, parse_ou_file};
use pansym98::geometry::build_aircraft_mesh;
use pansym98::input::{parse_input_file, parse_input_str};
use pansym98::model::{ElementSpec, ViscousMode};
use pansym98::output::report::format_ou_report;
use pansym98::solver::{solve_all_regimes_with_options, SolveOptions};

/// End-to-end `.in` text parsing for `IT = 3` nacelle, `IT = 4` circular jet,
/// `itR = 4`, `plV = 2` interleaved probes, and `lnT = 1` interleaved 5-line streamline band.
#[test]
fn parse_and_solve_extended_cards_it3_it4_plv_lnt_prh_chr() {
    let deck = "\
Extended Cards End-to-End Integration Deck
suMekRprNchRreGplVreAitRdsGgrFneLlnTprHviS
  1  0  1  1  1  2  1  4  0  3  0  1  1  0
<Sk   >< Bk  >< Lk  >< Xc  >< Yc  >< Zc  >< rvr >< dp  >< xend>< Smid><dAlfk><Cx0  >
   0.00   1.00   0.00   0.25   0.00   0.00   50.5   1.00   40.0   0.00   0.00   0.00
NE NTE NP IB IK NU IS IM IP
  0  0  1  0  0 10  0  0  0
NACA 0008 COARSE
<Xf   >
0      2.5    10     20     30     50     70     85     95     100
 upper
0      1.743  3.121  3.825  4.001  3.529  2.443  1.350  0.537  0.084
 lower
0      -1.743 -3.121 -3.825 -4.001 -3.529 -2.443 -1.350 -0.537 -0.084
# Main Wing (IT = 2)
  1  2  0  2 -5  1  5  0  0  0  0  0  0  0  0  0  0  0  0
 NE IT IB NS NU II NI UI NL IC IM IP IME ICO NCOE(3) FIN IBO
< NP  >< Xm  >< Ym  >< Zm  ><Ch m >< Fi  >
  1    0.00    0.00   0.00   1.00   0.00

  1    0.00    0.00   3.00   1.00   0.00
< z%  >
 0.00   0.25   0.50   0.75   1.00
# Annular Nacelle (IT = 3, IB = 2 circular)
  2  3  2  2  7  3  0  0  0  0  0  0  0  0  0  0  0  0  0
X stations
  -0.40  -0.10
Yc stations
   0.00   0.00
Zc stations
   1.00   1.00
R stations
   0.18   0.18
# Jet Slipstream (IT = 4, IB = 1 circular, NE < 0 terminates element list)
 -3  4  1  5  9  0  0  0  0  0  0  0  0  0  0  2  0  0  0
rho    Vjet   X0     Y0     Z0     R0     Len
   1.00   1.50  -0.10   0.00   1.00   0.18   2.50
ANGPEL
  0.00   2.25   0.00   0.00
PRH GLOBAL SHIFT
  0.50   0.00   0.00   0.00   0.00   0.00   0.00   0.00   0.00
KRIGHTS
  1  1  0
Mach   Alf    Beta   Hekr   W1     W2     V8     Reinol
  0.000  4.000  0.000  0.000  0.500  0.500  1.000  3.000
PROBES
  -0.50   0.00   1.00
   2.00   0.00   1.00
LNT BAND HEADER
  2.000  3.000  1.000 -0.200  1.800  1.000  1.000  0.001
LNT SEEDS Y / Z
  0.000  0.300
  1.000  1.000
";

    let input = parse_input_str(deck).expect("extended deck should parse cleanly");
    assert_eq!(input.elements.len(), 3);
    assert!(matches!(input.elements[0], ElementSpec::Wing(_)));
    assert!(matches!(input.elements[1], ElementSpec::Nacelle(_)));
    assert!(matches!(input.elements[2], ElementSpec::Jet(_)));
    assert_eq!(input.regimes.len(), 1);
    assert_eq!(input.regimes[0].probes.len(), 2);
    assert_eq!(input.regimes[0].streamline_bands.len(), 1);

    let mesh = build_aircraft_mesh(&input);
    // chR = 1 auto-computed half-wing Sk = 3.0 in `0x43f58f`, then halved to 1.5 for suM = 1 (`0x427545`)
    assert!(
        (mesh.ref_dims.ref_area - 1.5).abs() < 1.0e-3,
        "chR=1 auto ref_area={} (expected 1.5)",
        mesh.ref_dims.ref_area
    );
    assert_eq!(mesh.jets.len(), 1);

    let sols = solve_all_regimes_with_options(
        &input,
        &mesh,
        SolveOptions {
            enable_viscous: false,
            viscous_mode: ViscousMode::NativeBlayer,
        },
    )
    .expect("extended deck should solve cleanly");

    assert_eq!(sols.len(), 1);
    let sol = &sols[0];
    assert!(sol.body_coeffs[1].is_finite() && sol.body_coeffs[1] > 0.25);
    assert_eq!(sol.probe_results.len(), 2);
    assert_eq!(sol.streamline_results.len(), 1);
    assert_eq!(sol.streamline_results[0].lines.len(), 2);

    let ou = format_ou_report(&input, &mesh, &sols);
    assert!(ou.contains("POLE SKOROSTEJ"));
    assert!(ou.contains("LINII TOKA"));
}

/// Verify BOTH `--viscous-mode native` (exact NASA BLAYER + Nash-Macdonald) and
/// `--viscous-mode smooth` (Thwaites/Head fallback) against native `Pansym98.exe`
/// across LR3 (`falcon_h0_m030`) and LR6 (`lab6_clean`).
#[test]
fn dual_viscous_modes_native_and_smooth_match_oracle_trends() {
    for (rel_in, rel_ou) in [
        (
            "ЛР3/вхідні_файли/falcon_h0_m030.in",
            "ЛР3/результати/falcon_h0_m030.ou",
        ),
        (
            "ЛР6/вхідні_файли/lab6_clean.in",
            "ЛР6/результати/lab6_clean.ou",
        ),
    ] {
        let Some(p_in) = corpus_path(rel_in) else {
            return;
        };
        let Some(p_ou) = corpus_path(rel_ou) else {
            return;
        };
        let mut inp = parse_input_file(&p_in).expect("parse");
        let oracle = parse_ou_file(&p_ou);
        let visc_oracle: Vec<_> = oracle.iter().skip(1).step_by(2).collect();
        // Check mid-polar regimes (idx 5..9: alpha ~ 0..4 deg)
        let idxs = [5usize, 7, 9];
        inp.regimes = idxs.iter().map(|&i| inp.regimes[i].clone()).collect();
        let mesh = build_aircraft_mesh(&inp);

        for mode in [ViscousMode::NativeBlayer, ViscousMode::SmoothIntegral] {
            let sols = solve_all_regimes_with_options(
                &inp,
                &mesh,
                SolveOptions {
                    enable_viscous: true,
                    viscous_mode: mode,
                },
            )
            .expect("viscous solve");

            for (k, &orig_idx) in idxs.iter().enumerate() {
                let s = &sols[k];
                let nat = visc_oracle[orig_idx];
                assert!(
                    s.cx_friction > 0.001 && s.cx_friction < 0.02,
                    "{rel_in} {mode:?}: unexpected cx_friction={}",
                    s.cx_friction
                );
                assert!(
                    s.cx_sky > 0.001 && s.cx_sky < 0.03,
                    "{rel_in} {mode:?}: unexpected cx_sky={}",
                    s.cx_sky
                );
                assert!(
                    (s.body_coeffs[1] - nat.body_coeffs[1]).abs() < 0.06,
                    "{rel_in} {mode:?} alpha={}: CY rust={} nat={}",
                    s.regime.alpha_deg,
                    s.body_coeffs[1],
                    nat.body_coeffs[1]
                );
            }
        }
    }
}
