//! Physical, mathematical, and empirical constants extracted directly from
//! `Pansym98.exe` (`.rdata` section `0x0047a000..0x0047dcb8` and `.data`
//! section `0x0047e000..0x0048c000`).
//!
//! Keeping every binary constant named and traceable to its native virtual
//! address ensures the Rust reimplementation is 100% standalone (no runtime
//! dependency on `Pansym98.exe`) while preserving full auditability against
//! the original 1998 Fortran 77 executable.

/// Value of `PI` stored in `Pansym98.exe` `.rdata` at `0x0047abc0`.
/// Note: The original 1998 Fortran source had a minor literal typo
/// (`3.14159265389793` instead of `3.141592653589793`), within `3e-10`.
pub const PANSYM_PI: f64 = 3.141_592_653_897_93;

/// Value of `2 * PI` stored at `0x0047ac58`.
pub const PANSYM_TWO_PI: f64 = 6.283_185_307_795_86;

/// Value of `4 * PI` stored at `0x0047a728` (derived from `f32(4*pi)`).
pub const PANSYM_FOUR_PI: f64 = 12.566_370_010_375_977;

/// Value of `1 / (4 * PI)` used in induced-drag Trefftz sweep (`FUN_00424732`).
pub const INV_FOUR_PI: f64 = 1.0 / (4.0 * std::f64::consts::PI);

/// Degrees-per-radian factor stored at `0x0047a268` (`f32(57.3)` -> `f64`).
/// Used by `freestream_flow_setup` (`FUN_004127d8`) when converting input
/// angles `alpha` and `beta` from degrees to radians.
pub const DEG_PER_RAD_NATIVE: f64 = 57.299_999_237_060_55;

/// Standard `pi / 180` conversion factor for geometry rotations.
pub const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

/// Small geometric tolerance stored at `0x0047ab10` (`1e-5`).
pub const EPS_GEOM: f64 = 1.0e-5;

/// Tight numerical tolerance stored at `0x0047ac78` (`1e-9`).
pub const EPS_TIGHT: f64 = 1.0e-9;

/// Ratio of specific heats for air (`gamma = 1.4`).
pub const GAMMA_AIR: f64 = 1.4;
