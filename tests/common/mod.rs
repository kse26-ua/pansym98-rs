#![allow(dead_code)]
//! Oracle parser for native `Pansym98.exe` `.ou` output files.
//!
//! Used by integration tests to compare the Rust solver's computed panel
//! geometry, surface `Cp` distributions, body/wind aerodynamic coefficients,
//! skin-friction drag, and Trefftz-plane induced drag against archived
//! native `Pansym98.exe` `.ou` reference outputs.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Resolve an optional external benchmark corpus file from `PANSYM_CORPUS_DIR`.
///
/// Returns `None` when `PANSYM_CORPUS_DIR` is unset or the file is absent, so
/// external-corpus regression tests gracefully skip on fresh standalone clones.
pub fn corpus_path(rel: &str) -> Option<PathBuf> {
    let base = env::var_os("PANSYM_CORPUS_DIR")?;
    let p = PathBuf::from(base).join(rel);
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

/// Parsed aerodynamic summary for a single `(Mach, Alpha, Beta)` flight regime
/// from a native `Pansym98.exe` `.ou` output file.
#[derive(Debug, Clone)]
pub struct OracleRegime {
    pub mach: f64,
    pub alpha_deg: f64,
    pub beta_deg: f64,
    pub ground_height: f64,
    pub ref_area: f64,
    pub ref_chord: f64,
    pub ref_span: f64,
    /// Body-axis coefficients `(CX, CY, CZ, MX, MY, MZ)` from `cxcymz:SHAR`.
    pub body_coeffs: [f64; 6],
    /// Wind-axis coefficients `(CXV, CYV, CZV, MXV, MYV, MZV)`.
    pub wind_coeffs: [f64; 6],
    /// Skin-friction drag coefficient `CX_TREN`.
    pub cx_friction: Option<f64>,
    /// Compressibility/wave or secondary drag `CX_SK-Y`.
    pub cx_sky: Option<f64>,
    /// Trefftz-plane induced drag `CXIND`.
    pub cx_ind: Option<f64>,
    /// Trefftz-plane lift `CYIND`.
    pub cy_ind: Option<f64>,
    /// Effective aspect ratio `LAMBDAEF`.
    pub lambda_eff: Option<f64>,
    /// Per-strip `IBLOCK` panels `(x, y, z, u, v, w, cp, vn)`.
    pub blocks: Vec<OracleBlock>,
}

/// One spanwise strip (`IBLOCK`) in a native `.ou` file.
#[derive(Debug, Clone)]
pub struct OracleBlock {
    pub block_id: usize,
    pub area: f64,
    pub panels: Vec<OraclePanel>,
}

/// One panel collocation-point record from an `IBLOCK` table.
#[derive(Debug, Clone)]
pub struct OraclePanel {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub u: f64,
    pub v: f64,
    pub w: f64,
    pub cp: f64,
    pub vn: f64,
}

/// Parse a Fortran float token (including missing-leading-zero `-.123` or
/// adjacent minus signs such as `0.24238E-02-0.22415`).
pub fn split_fortran_floats(line: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            let b = bytes[i];
            if (b == b'+' || b == b'-') && i > start {
                let prev = bytes[i - 1];
                if prev != b'E' && prev != b'e' && prev != b'D' && prev != b'd' {
                    break;
                }
            }
            i += 1;
        }
        let tok = &line[start..i];
        let normalized = tok.replace('D', "E").replace('d', "e");
        if let Ok(v) = normalized.parse::<f64>() {
            out.push(v);
        }
    }
    out
}

/// Parse all converged flight regimes from a native `Pansym98.exe` `.ou` file.
pub fn parse_ou_file(path: &Path) -> Vec<OracleRegime> {
    let text = fs::read_to_string(path).expect("failed to read .ou file");
    let lines: Vec<&str> = text.lines().collect();
    let mut regimes = Vec::new();

    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if line.contains("MACH=") && line.contains("ALPHA=") {
            let mach = extract_after(line, "MACH=").unwrap_or(0.0);
            let alpha_deg = extract_after(line, "ALPHA=").unwrap_or(0.0);
            let beta_deg = extract_after(line, "BETA=").unwrap_or(0.0);
            let ground_height = extract_after(line, "H =").unwrap_or(0.0);

            let mut ref_area = 0.0;
            let mut ref_chord = 0.0;
            let mut ref_span = 0.0;
            let mut body_coeffs = [0.0; 6];
            let mut wind_coeffs = [0.0; 6];
            let mut cx_friction = None;
            let mut cx_sky = None;
            let mut cx_ind = None;
            let mut cy_ind = None;
            let mut lambda_eff = None;
            let mut blocks = Vec::new();
            let mut has_body = false;
            let mut has_wind = false;

            let mut j = i + 1;
            while j < lines.len() {
                let l = lines[j];
                if l.contains("MACH=") && l.contains("ALPHA=") {
                    break;
                }
                if l.contains("SHAR=") && l.contains("BHAR=") {
                    ref_area = extract_after(l, "SHAR=").unwrap_or(ref_area);
                    ref_chord = extract_after(l, "BHAR=").unwrap_or(ref_chord);
                    ref_span = extract_after(l, "RAZMAH=").unwrap_or(ref_span);
                } else if l.contains("IBLOCK=") && l.contains("AREA=") {
                    let block_id = extract_after(l, "IBLOCK=").unwrap_or(0.0) as usize;
                    let area = extract_after(l, "AREA=").unwrap_or(0.0);
                    let isize = extract_after(l, "ISIZE=").unwrap_or(0.0) as usize;
                    let mut panels = Vec::with_capacity(isize);
                    // Skip column header line (`I X Y Z U V W CP VN`)
                    let mut k = j + 2;
                    while k < lines.len() && panels.len() < isize {
                        let vals = split_fortran_floats(lines[k]);
                        if vals.len() >= 9 {
                            panels.push(OraclePanel {
                                x: vals[1],
                                y: vals[2],
                                z: vals[3],
                                u: vals[4],
                                v: vals[5],
                                w: vals[6],
                                cp: vals[7],
                                vn: vals[8],
                            });
                        } else {
                            break;
                        }
                        k += 1;
                    }
                    // Keep the first pass of IBLOCKs (in case viscous pass prints again)
                    if !blocks.iter().any(|b: &OracleBlock| b.block_id == block_id) {
                        blocks.push(OracleBlock {
                            block_id,
                            area,
                            panels,
                        });
                    }
                } else if !has_body && l.contains("cxcymz:SHAR") && j + 1 < lines.len() {
                    let vals = split_fortran_floats(lines[j + 1]);
                    if vals.len() >= 6 {
                        body_coeffs.copy_from_slice(&vals[..6]);
                        has_body = true;
                    }
                } else if !has_wind && l.contains("CXV") && l.contains("CYV") && j + 1 < lines.len() {
                    let vals = split_fortran_floats(lines[j + 1]);
                    if vals.len() >= 6 {
                        wind_coeffs.copy_from_slice(&vals[..6]);
                        has_wind = true;
                    }
                } else if l.contains("CX_TREN=") {
                    // Capture first non-zero or final viscous drag inside this block
                    if let Some(v) = extract_after(l, "CX_TREN=") {
                        if cx_friction.is_none() || v != 0.0 {
                            cx_friction = Some(v);
                        }
                    }
                    if let Some(v) = extract_after(l, "CX_SK-Y=") {
                        if cx_sky.is_none() || v != 0.0 {
                            cx_sky = Some(v);
                        }
                    }
                } else if l.contains("CXIND=") && cx_ind.is_none() {
                    cx_ind = extract_after(l, "CXIND=");
                    cy_ind = extract_after(l, "CYIND=");
                    lambda_eff = extract_after(l, "LAMBDAEF=");
                }
                j += 1;
            }

            if has_body {
                regimes.push(OracleRegime {
                    mach,
                    alpha_deg,
                    beta_deg,
                    ground_height,
                    ref_area,
                    ref_chord,
                    ref_span,
                    body_coeffs,
                    wind_coeffs,
                    cx_friction,
                    cx_sky,
                    cx_ind,
                    cy_ind,
                    lambda_eff,
                    blocks,
                });
            }
            i = j;
        } else {
            i += 1;
        }
    }

    regimes
}

fn extract_after(line: &str, key: &str) -> Option<f64> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    split_fortran_floats(rest).into_iter().next()
}
