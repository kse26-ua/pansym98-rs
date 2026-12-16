//! Exact IEEE-754 numerical constants and bivariate correlation tables extracted
//! from `Pansym98.exe`'s `.data` section (`0x47a4b0..0x47a840` and `0x481870..0x481ae4`).
//!
//! These tables implement the hybrid boundary-layer closure embedded in `Pansym98.exe`:
//! - **Laminar / transition** (`0x41aede`, `0x41c703`, `0x41ef0e`, `0x41bab2`):
//!   NASA TN D-5681 `BLAYER` (McNally, 1970) — Cohen–Reshotko (1956) compressible
//!   laminar integral correlations and Schlichting–Ulrich–Granville transition;
//! - **Turbulent** (`0x421942`): Nash–Macdonald (1966) compressible turbulent
//!   equilibrium boundary-layer method with BGK trailing-edge ramp;
//! - **Wake drag & relaxation** (`0x40be11`, `0x419d24`): compressible Squire–Young
//!   with Hoerner/Nash trailing-edge base drag and history under-relaxation.

// ============================================================================
// Gas-dynamic & atmosphere reference constants (`0x47a6e4..0x47a7ac`, `0x481aa0..0x481ae4`)
// ============================================================================

/// Ratio of specific heats `gamma = 1.4` (`0x47a790`).
pub const GAMMA_AIR: f64 = 1.4;
/// Adiabatic recovery factor `r = 0.89` (`0x47a780`).
pub const RECOVERY_FACTOR: f64 = 0.89;
/// Reference sea-level static temperature `T_inf = 288.16 K` (`0x47a704` / `0x481aac`).
pub const T_REF_K: f64 = 288.16;
/// Reference sea-level dynamic viscosity `mu_ref = 1.777029e-5 Pa*s` (`0x481ab4`).
pub const MU_REF_SI: f64 = 1.777_029e-5;
/// Sutherland constant `S = 110.33 K` (`0x47a6f0`).
pub const SUTHERLAND_K: f64 = 110.33;
/// Minimum Mach floor inside `viscous_closure_integration` (`0x47a520`).
pub const MACH_MIN_BL: f64 = 0.10;
/// Compressibility threshold `M^2 >= 1e-4` (`0x47a690`).
pub const MACH_SQ_EPS: f64 = 1.0e-4;

// ============================================================================
// Smooth history relaxation constants (`smooth_viscous_history`, `0x419d24`)
// ============================================================================

/// Base relaxation weight `omega_0 = 0.125` (`0x47a73c`).
pub const HISTORY_OMEGA_BASE: f64 = 0.125;
/// Lift-weighted increment `omega_rate = 0.05` (`0x47a738`).
pub const HISTORY_OMEGA_RATE: f64 = 0.05;
/// `|Cl|` multiplier `s_mag = 2.0` (`0x47a4b8`).
pub const HISTORY_CL_SCALE: f64 = 2.0;

// ============================================================================
// Cohen–Reshotko (1956) compressible laminar bivariate polynomials (4x4, `0x4818e8..0x4819a4`)
//
// Evaluated by `monomial_series_accumulate` (`0x42155e`) as:
//   sum_{i=0..4} sum_{j=0..4} C[i][j] * S_w^i * n^j
// where `S_w = T_w / T_0 - 1` (0 for adiabatic wall) and `n` is the Cohen–Reshotko
// pressure-gradient parameter (`n_sep = 0.07` at `0x47a5c4`).
// ============================================================================

/// Cohen–Reshotko separation limit `n_sep = 0.07` (`0x47a5c4`).
pub const COHEN_RESHOTKO_N_SEP: f64 = 0.07;

/// Cohen–Reshotko `N(S_w, n)` bivariate 4x4 coefficient matrix (`0x4818e8..0x481924`).
/// Wait: at `S_w = 0, n = 0`, `N(0,0) = 0.44`? Note `0x4818e8` is `H_tr` / `N` derivative
/// polynomial; rows correspond to powers of `S_w` (0..3), columns to powers of `n` (0..3).
pub const CR_POLY_A_4X4: [[f64; 4]; 4] = [
    [8.02829, -4.30978, 88.8244, 36.4336],
    [2.71101, -7.42259, 242.293, -16.293],
    [-0.16394, -7.61942, 286.9795, 64.11186],
    [-0.16758, -3.70289, 130.8107, 111.3276],
];

/// Cohen–Reshotko transformed shape-factor polynomial `H_tr(S_w, n)` (`0x481928..0x481964`).
/// At adiabatic flat plate (`S_w = 0, n = 0`), note `H_tr` with `S_w=0` uses the Blasius
/// relation (`H_tr(0) = 2.59`, `2.02056` is the `H_tr - 0.57` or Reynolds-analogy table).
pub const CR_POLY_HTR_4X4: [[f64; 4]; 4] = [
    [2.02056, -19.7211, -24.0495, -1400.002],
    [-0.050979, -10.88012, 62.4419, -5081.76],
    [-0.014343, 2.279845, 129.7008, -6257.848],
    [0.0270567, -1.677051, 57.4397, -2552.266],
];

/// Cohen–Reshotko wall-shear parameter `l(S_w, n)` (`0x481968..0x4819a4`).
/// At adiabatic flat plate (`S_w = 0, n = 0`): `l(0, 0) = 0.224488` (Blasius `0.2205`).
pub const CR_POLY_L_4X4: [[f64; 4]; 4] = [
    [0.224488, -1.91539, -9.894, -68.13488],
    [-0.001512, -1.4768, -10.52925, -152.2781],
    [-0.002406, -0.015629, -1.45743, -126.2339],
    [0.000752, 0.005385, 0.917838, -39.40644],
];

// ============================================================================
// Schlichting–Ulrich instability & Granville transition tables (`0x481870..0x481a9c`)
// ============================================================================

/// Granville `K_bar` abscissae (`0x4818ac..0x4818e4`, 15 entries).
pub const GRANVILLE_KBAR_X: [f64; 15] = [
    -1.0, -0.04, -0.03, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.04,
    1.0,
];

/// Granville `Delta_Re_theta(K_bar)` ordinates (`0x481870..0x4818a8`, 15 entries).
pub const GRANVILLE_DRE_Y: [f64; 15] = [
    400.0, 440.0, 450.0, 500.0, 540.0, 600.0, 700.0, 820.0, 1000.0, 1200.0, 1420.0, 1720.0, 2060.0,
    3200.0, 64000.0,
];

/// Granville polynomial `Delta_Re_theta(K_bar)` for selector `0` (`0x4819a8..0x4819bc`).
pub const GRANVILLE_POLY: [f64; 6] = [
    903.785,
    26_365.0,
    385_695.0,
    1_110_440.0,
    -4.538_53e7,
    -7.702_76e7,
];

/// Schlichting–Ulrich instability polynomial `ln(Re_theta_i)` vs `K` (`0x4819c0..0x4819d4`).
/// At `K = 0` (flat plate): `exp(5.47073) = 237.6`.
pub const SCHLICHTING_LN_RE_POLY: [f64; 6] = [
    5.47073,
    43.6053,
    227.198,
    -2067.04,
    -27_172.7,
    13_691.2,
];

/// Compressibility transition factor abscissae (`Re_x` / temperature index, `0x481a10..0x481a2c`).
pub const TRANS_COMP_X: [f64; 8] = [120.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 1000.0];
/// Compressibility transition factor ordinates (`0x4819f0..0x481a0c`).
pub const TRANS_COMP_Y: [f64; 8] = [1.0, 0.995, 0.695, 0.418, 0.216, 0.06, 0.0, 0.0];

/// Free-stream turbulence intensity abscissae (`0x481a68..0x481a9c`, 14 entries).
pub const TRANS_TURB_X: [f64; 14] = [
    0.0, 0.3, 0.6, 0.84, 1.2, 2.1, 2.96, 3.6, 4.8, 6.0, 7.2, 8.4, 10.0, 100.0,
];
/// Free-stream turbulence transition multiplier (`0x481a30..0x481a64`, 14 entries).
pub const TRANS_TURB_Y: [f64; 14] = [
    1.13, 1.13, 0.865, 0.74, 0.662, 0.495, 0.37, 0.291, 0.148, 0.071, 0.032, 0.018, 0.0, 0.0,
];

// ============================================================================
// Nash–Macdonald (1966) compressible turbulent constants (`0x47a4b0..0x47a500`)
// ============================================================================

/// Inner fixed-point tolerance on `|dG / G|` (`0x47a4b0`).
pub const NM_TOL_G: f64 = 0.005;
/// Inner fixed-point tolerance on `|d(dtheta/ds) / (dtheta/ds)|` (`0x47a4b4`).
pub const NM_TOL_DTH: f64 = 5.0e-5;
/// Clauser equilibrium `G = 6.1 * sqrt(Pi + 1.81) - 1.7` (`0x47a4bc..0x47a4c4`).
pub const NM_G_COEFF: f64 = 6.1;
pub const NM_G_SHIFT: f64 = 1.81;
pub const NM_G_OFFSET: f64 = 1.7;
/// Clauser `Pi` clamp bounds `[-1.5, 10000.0]` (`0x47a4c8`, `0x47a4cc`).
pub const NM_PI_MIN: f64 = -1.5;
pub const NM_PI_MAX: f64 = 10_000.0;
/// Nash–Macdonald turbulent separation limit `Gamma_sep = 0.004` (`0x47a4d0`).
pub const NM_GAMMA_SEP: f64 = 0.004;
/// Nash–Macdonald skin-friction law constants (`0x47a4d4..0x47a4e8`):
/// `1/zeta = (2.4711 * ln(theta * R_fac) + 4.75) * f_M + 1.5 * G + 1724 / (G^2 + 200) - 16.87`.
pub const NM_CF_SUB: f64 = 16.87;
pub const NM_CF_NUM: f64 = 1724.0;
pub const NM_CF_DEN: f64 = 200.0;
pub const NM_CF_B: f64 = 4.75;
pub const NM_CF_A: f64 = 2.4711;
pub const NM_CF_G: f64 = 1.5;
/// Momentum-thickness floor `1e-5` (`0x47a4ec`).
pub const NM_THETA_MIN: f64 = 1.0e-5;
/// Compressible shape-factor scaling `f_H = 1 + 0.178 * M^2` (`0x47a4f0`).
pub const NM_FH_M2: f64 = 0.178;
/// Compressible Reynolds factor `R_fac = (1 - 0.134*M^2 + 0.027*M^3) * (rho*U/mu)` (`0x47a4f4..0x47a4f8`).
pub const NM_RFAC_M2: f64 = 0.134;
pub const NM_RFAC_M3: f64 = 0.027;
/// Compressible `f_M = 1 + 0.066*M^2 - 0.008*M^3` (`0x47a4fc..0x47a500`).
pub const NM_FM_M2: f64 = 0.066;
pub const NM_FM_M3: f64 = 0.008;
/// BGK trailing-edge ramp start floor `0.90` (`0x47a528`).
pub const BGK_RAMP_FLOOR: f64 = 0.90;
