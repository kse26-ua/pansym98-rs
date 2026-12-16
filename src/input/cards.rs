//! Fixed-width Fortran `.in` card reader for `Pansym98`.
//!
//! Reconstructs the sequential fixed-column input grammar of
//! `panel_aero_calc_main` (native `0x4018c8`), `input_card_dispatch_driver`
//! (`0x427070`), `section_profile_normalize_emit` (`0x43fd18`),
//! `geometry_input_assembly_driver` (`0x432360`), and
//! `panel_record_build_driver` (`0x42b357`).

use std::io::{self, Error, ErrorKind};

use crate::constants::{DEG_PER_RAD_NATIVE, EPS_GEOM, PANSYM_PI, PANSYM_TWO_PI};
use crate::geometry::airfoil::normalize_airfoil;
use crate::model::{
    AirfoilProfile, ElementSpec, FlightRegime, FuselageElement, JetElement, NacelleElement,
    PansymInput, RefDims, RigidTransform, RunConfig, StreamlineBandSpec, Vec3, WingElement,
    WingSectionDef,
};

/// Line-buffered cursor over a `.in` text file supporting Fortran fixed-width
/// field parsing (`I3`, `F7.0`, `I3,4X,5F7.0`, and free-format `"column"` rows).
struct LineReader<'a> {
    lines: Vec<&'a str>,
    pos: usize,
}

impl<'a> LineReader<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            lines: text.lines().collect(),
            pos: 0,
        }
    }

    fn next_line(&mut self) -> io::Result<&'a str> {
        if self.pos < self.lines.len() {
            let line = self.lines[self.pos];
            self.pos += 1;
            Ok(line)
        } else {
            Err(Error::new(
                ErrorKind::UnexpectedEof,
                format!("unexpected EOF in .in file at line {}", self.pos + 1),
            ))
        }
    }

    fn next_line_opt(&mut self) -> Option<&'a str> {
        if self.pos < self.lines.len() {
            let line = self.lines[self.pos];
            self.pos += 1;
            Some(line)
        } else {
            None
        }
    }

    /// Parse `count` fixed-width `I3` integers from a single line (`(21I3)` / `(20I3)`).
    /// Blank fields evaluate to `0`, matching Fortran `BN` edit semantics.
    fn read_i3_row(&mut self, count: usize) -> io::Result<Vec<i32>> {
        let line = self.next_line()?;
        Ok(parse_fixed_ints(line, 3, count))
    }

    /// Parse `count` fixed-width `F7.0` floats across `ceil(count / 10)` lines (`(10F7.0)`).
    fn read_f7_vec(&mut self, count: usize) -> io::Result<Vec<f64>> {
        let mut out = Vec::with_capacity(count);
        let mut remaining = count;
        while remaining > 0 {
            let take = remaining.min(10);
            let line = self.next_line()?;
            out.extend(parse_fixed_floats(line, 7, take));
            remaining -= take;
        }
        Ok(out)
    }

    /// Parse a single row of up to `count` `F7.0` floats (`(3F7.0)` / `(9F7.0)` / `(10F7.0)`).
    fn read_f7_row(&mut self, count: usize) -> io::Result<Vec<f64>> {
        let line = self.next_line()?;
        Ok(parse_fixed_floats(line, 7, count))
    }
}

/// Extract `count` fixed-width integer fields of width `w` bytes (ASCII cols).
/// Falls back gracefully if a line is shorter than `count * w`.
fn parse_fixed_ints(line: &str, width: usize, count: usize) -> Vec<i32> {
    let bytes = line.as_bytes();
    let mut vals = Vec::with_capacity(count);
    for idx in 0..count {
        let start = idx * width;
        if start >= bytes.len() {
            vals.push(0);
            continue;
        }
        let end = (start + width).min(bytes.len());
        let slice = std::str::from_utf8(&bytes[start..end]).unwrap_or("").trim();
        let v = if slice.is_empty() {
            0
        } else {
            slice.parse::<i32>().unwrap_or(0)
        };
        vals.push(v);
    }
    vals
}

/// Extract `count` fixed-width floating-point fields of width `w` bytes.
/// Blank fields evaluate to `0.0`; Fortran `D`/`d` exponents are supported.
fn parse_fixed_floats(line: &str, width: usize, count: usize) -> Vec<f64> {
    let bytes = line.as_bytes();
    let mut vals = Vec::with_capacity(count);
    for idx in 0..count {
        let start = idx * width;
        if start >= bytes.len() {
            vals.push(0.0);
            continue;
        }
        let end = (start + width).min(bytes.len());
        let slice = std::str::from_utf8(&bytes[start..end]).unwrap_or("").trim();
        let v = if slice.is_empty() {
            0.0
        } else {
            slice
                .replace('D', "E")
                .replace('d', "e")
                .parse::<f64>()
                .unwrap_or(0.0)
        };
        vals.push(v);
    }
    vals
}

/// Parse a free-format whitespace-delimited row of floats (used for `"column"` mode).
fn parse_free_floats(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .filter_map(|tok| tok.replace('D', "E").replace('d', "e").parse::<f64>().ok())
        .collect()
}

/// Parse a `(I3, 4X, NF7.0)` wing section row (`0x482b98` / `0x482b6c`).
fn parse_wing_section_row(line: &str, float_count: usize) -> (i32, Vec<f64>) {
    let bytes = line.as_bytes();
    let np = if bytes.is_empty() {
        0
    } else {
        let end = 3.min(bytes.len());
        std::str::from_utf8(&bytes[0..end])
            .unwrap_or("")
            .trim()
            .parse::<i32>()
            .unwrap_or(0)
    };
    let rest = if bytes.len() > 7 {
        std::str::from_utf8(&bytes[7..]).unwrap_or("")
    } else {
        ""
    };
    let floats = parse_fixed_floats(rest, 7, float_count);
    (np, floats)
}

/// Parse a complete `Pansym98` `.in` text document into a typed `PansymInput`.
pub fn parse_input_str(text: &str) -> io::Result<PansymInput> {
    let mut r = LineReader::new(text);

    // 1. Title card (A80) + skipped control header comment
    let title = r.next_line()?.trim_end().to_string();
    let _ctrl_hdr = r.next_line()?;

    // 2. Control row: 15 I3 fields (native 0x40235f..0x40256f)
    let ctrl = r.read_i3_row(15)?;
    let raw_vis = ctrl[13];
    let side_output_flag = raw_vis < 0;
    let mut viscous_iters = raw_vis.abs();
    if viscous_iters == 1 {
        // Native 0x40271f..0x402734: viS == 1 is expanded to 6 viscous passes.
        viscous_iters = 6;
    }

    let config = RunConfig {
        title,
        symmetry: ctrl[0],
        ground_effect: ctrl[1],
        print_level: ctrl[2],
        ref_dims_mode: ctrl[3],
        regime_count: ctrl[4].max(0) as usize,
        probe_count: ctrl[5].max(0) as usize,
        read_comments: ctrl[6],
        outer_iters: ctrl[7],
        dsg: ctrl[8],
        graphics_mode: ctrl[9],
        nonlinear_wake: ctrl[10],
        streamline_flag: ctrl[11],
        global_transform_flag: ctrl[12],
        viscous_iters,
        side_output_flag,
        extra_flag: ctrl[14],
    };

    // 3. Reference dimensions row (present iff chR != 0, native 0x40273d..0x4029b3)
    let mut ref_dims = RefDims::default();
    if config.ref_dims_mode != 0 {
        if config.read_comments == 1 {
            let _ref_comment = r.next_line()?;
        }
        let vals = r.read_f7_row(9)?;
        ref_dims.ref_area = vals[0];
        ref_dims.ref_chord = if vals[1] == 0.0 { 1.0 } else { vals[1] };
        ref_dims.ref_span = if vals[2] == 0.0 { 1.0 } else { vals[2] };
        ref_dims.cg = Vec3::new(vals[3], vals[4], vals[5]);
        ref_dims.rvr = if vals[6] == 0.0 { 1.0 } else { vals[6] };
        ref_dims.wake_step = if vals[7] == 0.0 { 1.0 } else { vals[7] };
        ref_dims.wake_x_end = if vals[8] == 0.0 { 1.0 } else { vals[8] };
    }

    // 4. Element card loop (until NE < 0, native 0x427070..0x42720f)
    let mut airfoils: Vec<AirfoilProfile> = Vec::new();
    let mut elements: Vec<ElementSpec> = Vec::new();

    loop {
        let elem_title = r.next_line()?.trim_end().to_string();
        let hdr = r.read_i3_row(19)?;
        let ne = hdr[0];
        let it = hdr[1];

        match it {
            0 => {
                let airfoil = parse_airfoil_card(&mut r, &elem_title, &hdr)?;
                // Replace if duplicate ID, otherwise append
                if let Some(existing) = airfoils.iter_mut().find(|a| a.id == airfoil.id) {
                    *existing = airfoil;
                } else {
                    airfoils.push(airfoil);
                }
            }
            1 => {
                let fuse = parse_fuselage_card(&mut r, &elem_title, &hdr)?;
                elements.push(ElementSpec::Fuselage(fuse));
            }
            2 => {
                let wing = parse_wing_card(&mut r, &elem_title, &hdr)?;
                elements.push(ElementSpec::Wing(wing));
            }
            3 => {
                let nac = parse_nacelle_card(&mut r, &elem_title, &hdr)?;
                elements.push(ElementSpec::Nacelle(nac));
            }
            4 => {
                let jet = parse_jet_card(&mut r, &elem_title, &hdr)?;
                elements.push(ElementSpec::Jet(jet));
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "unsupported element type IT={} (NE={}, title='{}')",
                        it, ne, elem_title
                    ),
                ));
            }
        }

        if ne < 0 {
            break;
        }
    }

    // 5. ANGPEL card (native 0x427450..0x4274f6)
    let _angpel_hdr = r.next_line()?;
    let ang_vals = r.read_f7_row(4)?;
    let wake_angle_deg = ang_vals[0];
    let wake_aux_vec = Vec3::new(ang_vals[1], ang_vals[2], ang_vals[3]);

    // 6. Optional global aircraft shift/rotate card (prH != 0, native 0x427500 -> 0x43aa85)
    let global_transform = if config.global_transform_flag != 0 {
        let _hdr = r.next_line()?;
        let tf = r.read_f7_row(9)?;
        Some(RigidTransform {
            offset: Vec3::new(tf[0], tf[1], tf[2]),
            pivot: Vec3::new(tf[3], tf[4], tf[5]),
            angles_deg: Vec3::new(tf[6], tf[7], tf[8]),
        })
    } else {
        None
    };

    // 7. KRIGHTS card (native 0x403108..0x40317a)
    let mut krights = [1, 1, 0, 0, 0];
    let mut regimes = Vec::new();
    if let Some(_kr_hdr) = r.next_line_opt() {
        if let Ok(kr) = r.read_i3_row(5) {
            krights.copy_from_slice(&kr[..5]);
        }
        // 8. Flight regimes (1..=reG), each preceded by 1 comment line and optionally
        //    followed by interleaved `plV` probe cards (0x4267a4) and `lnT` streamline
        //    band cards (0x42558c) inside the regime loop (native 0x404790).
        let n_reg = config.regime_count.max(1);
        for _ in 0..n_reg {
            if r.next_line_opt().is_none() {
                break;
            }
            let Some(line) = r.next_line_opt() else {
                break;
            };
            let vals = parse_fixed_floats(line, 7, 8);

            // Optional per-regime `plV` off-body velocity probes (0x4267a4)
            let mut probes = Vec::new();
            if config.probe_count > 0 && r.next_line_opt().is_some() {
                for _ in 0..config.probe_count {
                    let Some(pl) = r.next_line_opt() else {
                        break;
                    };
                    let pv = parse_fixed_floats(pl, 7, 3);
                    probes.push(Vec3::new(pv[0], pv[1], pv[2]));
                }
            }

            // Optional per-regime `lnT` streamline band specs (0x42558c)
            let mut streamline_bands = Vec::new();
            if config.streamline_flag > 0 {
                for _ in 0..(config.streamline_flag as usize) {
                    if r.next_line_opt().is_none() {
                        break;
                    }
                    let Some(param_line) = r.next_line_opt() else {
                        break;
                    };
                    let p = parse_fixed_floats(param_line, 7, 8);
                    let n_sl = (p[0].round().max(1.0) as usize).min(100);
                    let n_xs = (p[1].round().max(1.0) as usize).min(200);
                    let dir_sign = if p[2] == 0.0 { 1.0 } else { p[2].signum() };
                    let x_start = if p[3] == 0.0 && p[4] == 0.0 { 490.0 } else { p[3] };
                    let x_end = if p[3] == 0.0 && p[4] == 0.0 { 470.0 } else { p[4] };
                    let dx_step = if p[5].abs() < EPS_GEOM { 5.0 } else { p[5].abs() };
                    let step_scale = if p[6].abs() < EPS_GEOM { 1.2 } else { p[6] };
                    let tol = if p[7].abs() < EPS_GEOM { 1.0 } else { p[7] };

                    if r.next_line_opt().is_none() {
                        break;
                    }
                    let y_init = r.read_f7_vec(n_sl).unwrap_or_default();
                    let z_init = r.read_f7_vec(n_sl).unwrap_or_default();
                    streamline_bands.push(StreamlineBandSpec {
                        n_streamlines: n_sl,
                        n_x_stations: n_xs,
                        dir_sign,
                        x_start,
                        x_end,
                        dx_step,
                        step_scale,
                        tol,
                        y_init,
                        z_init,
                    });
                }
            }

            regimes.push(FlightRegime {
                mach: vals[0],
                alpha_deg: vals[1],
                beta_deg: vals[2],
                ground_height: vals[3],
                w1: vals[4],
                w2: vals[5],
                v8: vals[6],
                reynolds_millions: vals[7],
                probes,
                streamline_bands,
            });
        }
    }

    Ok(PansymInput {
        config,
        ref_dims,
        airfoils,
        elements,
        wake_angle_deg,
        wake_aux_vec,
        global_transform,
        krights,
        regimes,
    })
}

/// Parse an `IT = 0` airfoil card (`section_profile_normalize_emit`, native `0x43fd18`).
fn parse_airfoil_card(
    r: &mut LineReader<'_>,
    title: &str,
    hdr: &[i32],
) -> io::Result<AirfoilProfile> {
    let np = hdr[2];
    let ib = hdr[3];
    let nu = hdr[5].max(0) as usize;
    let is_sym = hdr[6];
    let im = hdr[7];
    let ip = hdr[8];

    // Mandatory comment line probed for "column"/"COLUMN" (0x43fd60)
    let comment = r.next_line()?;
    let column_mode = comment.to_ascii_lowercase().contains("column");

    let (raw_x, raw_y) = match ib {
        0 => {
            if column_mode {
                let _hdr = r.next_line()?;
                let mut x = Vec::with_capacity(nu);
                let mut yu = Vec::with_capacity(nu);
                let mut yl = Vec::with_capacity(nu);
                for _ in 0..nu {
                    let row = parse_free_floats(r.next_line()?);
                    x.push(*row.first().unwrap_or(&0.0));
                    let u = *row.get(1).unwrap_or(&0.0);
                    let l = if is_sym == 1 {
                        -u
                    } else {
                        *row.get(2).unwrap_or(&0.0)
                    };
                    yu.push(u);
                    yl.push(l);
                }
                pack_upper_lower(&x, &yu, &yl)
            } else {
                let _x_hdr = r.next_line()?;
                let x = r.read_f7_vec(nu)?;
                let _yu_hdr = r.next_line()?;
                let yu = r.read_f7_vec(nu)?;
                let yl = if is_sym == 1 {
                    yu.iter().map(|&v| -v).collect()
                } else {
                    let _yl_hdr = r.next_line()?;
                    r.read_f7_vec(nu)?
                };
                pack_upper_lower(&x, &yu, &yl)
            }
        }
        1 => {
            // Camber + half-thickness (0x440330)
            let _x_hdr = r.next_line()?;
            let x = r.read_f7_vec(nu)?;
            let _yc_hdr = r.next_line()?;
            let yc = r.read_f7_vec(nu)?;
            let _th_hdr = r.next_line()?;
            let th = r.read_f7_vec(nu)?;
            let yu: Vec<f64> = yc.iter().zip(&th).map(|(&c, &t)| c + t).collect();
            let yl: Vec<f64> = yc.iter().zip(&th).map(|(&c, &t)| c - t).collect();
            pack_upper_lower(&x, &yu, &yl)
        }
        2 => {
            // Full wrap-around contour TE(lower) -> LE -> TE(upper) (0x44037c)
            let _x_hdr = r.next_line()?;
            let x = r.read_f7_vec(nu)?;
            let _y_hdr = r.next_line()?;
            let y = r.read_f7_vec(nu)?;
            (x, y)
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("unsupported airfoil IB={} for NP={}", ib, np),
            ));
        }
    };

    // Optional modification card (IM != 0 || IP != 0, native 0x440750)
    let (mut my_scale, x_rot, fi_rot, cmax_pct) = if im != 0 || ip != 0 {
        let _mod_hdr = r.next_line()?;
        let vals = r.read_f7_row(4)?;
        (vals[0], vals[1], vals[2], vals[3])
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    if my_scale < EPS_GEOM {
        my_scale = 1.0;
    }

    let apply_cmax = (im == 1 || ip == 1) && cmax_pct > 0.0;
    Ok(normalize_airfoil(
        np,
        title.to_string(),
        &raw_x,
        &raw_y,
        my_scale,
        x_rot,
        fi_rot,
        if apply_cmax { Some(cmax_pct) } else { None },
    ))
}

/// Pack separate `(X, Y_upper, Y_lower)` arrays (ordered LE -> TE) into a single
/// clockwise contour ordered TE(lower) -> LE -> TE(upper) (`0x44037c..0x440645`).
fn pack_upper_lower(x: &[f64], yu: &[f64], yl: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut cx = Vec::with_capacity(2 * n.saturating_sub(1) + 1);
    let mut cy = Vec::with_capacity(2 * n.saturating_sub(1) + 1);
    for k in 0..n {
        cx.push(x[n - 1 - k]);
        cy.push(yl[n - 1 - k]);
    }
    for k in 1..n {
        cx.push(x[k]);
        cy.push(yu[k]);
    }
    (cx, cy)
}

/// Parse an `IT = 2` wing card (`panel_record_build_driver`, native `0x42b357`).
fn parse_wing_card(r: &mut LineReader<'_>, title: &str, hdr: &[i32]) -> io::Result<WingElement> {
    let id = hdr[0].abs();
    let ib = hdr[2];
    let ns = hdr[3].max(0) as usize;
    let nu_raw = hdr[4];
    let ii = hdr[5];
    let ni = hdr[6].max(0) as usize;
    let nl = if hdr[8] == 0 { 1 } else { hdr[8].max(0) as usize };
    let ic = hdr[9];
    let im = hdr[10];
    let ip = hdr[11];
    let ime = if hdr[12] == 0 { 1 } else { hdr[12] };
    let ico = hdr[13];
    let ncoe = [hdr[14], hdr[15], hdr[16]];
    let ibo = hdr[17];
    let fin = hdr[18];

    // Mandatory comment line (column names `NE IT IB NS ...`, 0x42b390)
    let _col_hdr = r.next_line()?;

    // Read NS defining section rows (each preceded by 1 comment/blank line!)
    let mut sections = Vec::with_capacity(ns);
    if ib.abs() == 0 {
        for _ in 0..ns {
            let _sec_hdr = r.next_line()?;
            let line = r.next_line()?;
            let (np, f) = parse_wing_section_row(line, 5);
            let le = Vec3::new(f[0], f[1], f[2]);
            let chord = f[3];
            let twist_deg = f[4];
            sections.push(WingSectionDef {
                airfoil_id: np,
                le,
                te: Vec3::new(le.x + chord, le.y, le.z),
                chord,
                twist_deg,
            });
        }
    } else if ib.abs() == 1 {
        for _ in 0..ns {
            let _sec_hdr = r.next_line()?;
            let line = r.next_line()?;
            let (np, f) = parse_wing_section_row(line, 6);
            let le = Vec3::new(f[0], f[1], f[2]);
            let te = Vec3::new(f[3], f[4], f[5]);
            let chord = ((le.x - te.x).powi(2) + (le.z - te.z).powi(2)).sqrt();
            sections.push(WingSectionDef {
                airfoil_id: np,
                le,
                te,
                chord,
                twist_deg: 0.0,
            });
        }
    } else {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("unsupported wing IB={} for NE={}", ib, id),
        ));
    }

    // Explicit chordwise x/c stations when 1 <= NU <= 100 (0x42b7a6)
    let chord_stations = if (1..=100).contains(&nu_raw) {
        let _hdr = r.next_line()?;
        r.read_f7_vec(nu_raw as usize)?
    } else {
        Vec::new()
    };

    // Optional cards in native order: IC -> IM -> IP -> II
    if ic != 0 {
        let _ic_hdr = r.next_line()?;
        let _ic_vals = r.read_f7_row(6)?;
    }

    let scale = if im != 0 {
        let _im_hdr = r.next_line()?;
        let s = r.read_f7_row(3)?;
        Some(Vec3::new(s[0], s[1], s[2]))
    } else {
        None
    };

    let transform = if ip != 0 {
        let _ip_hdr = r.next_line()?;
        let tf = r.read_f7_row(9)?;
        Some(RigidTransform {
            offset: Vec3::new(tf[0], tf[1], tf[2]),
            pivot: Vec3::new(tf[3], tf[4], tf[5]),
            angles_deg: Vec3::new(tf[6], tf[7], tf[8]),
        })
    } else {
        None
    };

    let span_fractions = if ii != 0 && ni > 0 {
        let _ii_hdr = r.next_line()?;
        Some(r.read_f7_vec(ni)?)
    } else {
        None
    };

    Ok(WingElement {
        id,
        name: title.to_string(),
        ib,
        ime,
        wake_panels: nl,
        nu_raw,
        chord_stations,
        sections,
        scale,
        transform,
        span_fractions,
        ibo,
        fin,
        ico,
        ncoe,
    })
}

/// Parse an `IT = 1` fuselage card (`geometry_input_assembly_driver`, native `0x432360`).
fn parse_fuselage_card(
    r: &mut LineReader<'_>,
    title: &str,
    hdr: &[i32],
) -> io::Result<FuselageElement> {
    let id = hdr[0].abs();
    let ib = hdr[2];
    let ns = hdr[3].max(0) as usize;
    let nu = hdr[4].max(0) as usize;
    let ii = hdr[5];
    let ni = hdr[6];
    let ui = hdr[7];
    let nl = if hdr[8] == 0 { nu } else { hdr[8].max(0) as usize };
    let ic = hdr[9];
    let im = hdr[10];
    let ip = hdr[11];
    let ime = if hdr[12] == 0 { 3 } else { hdr[12] };
    let ico = hdr[13];
    let ncoe = [hdr[14], hdr[15], hdr[16]];
    let fin = hdr[18];

    // Mandatory comment line probed for "column"/"COLUMN"
    let comment = r.next_line()?;
    let column_mode = comment.to_ascii_lowercase().contains("column");

    let mut sections: Vec<Vec<Vec3>> = Vec::with_capacity(ns);
    match ib.abs() {
        0 => {
            let _hdr = r.next_line()?;
            for _ in 0..ns {
                let xs = r.read_f7_vec(nu)?;
                let ys = r.read_f7_vec(nu)?;
                let zs = r.read_f7_vec(nu)?;
                sections.push(
                    (0..nu)
                        .map(|j| Vec3::new(xs[j], ys[j], zs[j]))
                        .collect(),
                );
            }
        }
        1 => {
            let _hdr = r.next_line()?;
            if column_mode {
                for _ in 0..ns {
                    let mut sec = Vec::with_capacity(nu);
                    for _ in 0..nu {
                        let vals = parse_free_floats(r.next_line()?);
                        sec.push(Vec3::new(
                            *vals.first().unwrap_or(&0.0),
                            *vals.get(1).unwrap_or(&0.0),
                            *vals.get(2).unwrap_or(&0.0),
                        ));
                    }
                    sections.push(sec);
                }
            } else {
                let xs = r.read_f7_vec(ns)?;
                let _yz_hdr = r.next_line()?;
                for &x_val in xs.iter().take(ns) {
                    let ys = r.read_f7_vec(nu)?;
                    let zs = r.read_f7_vec(nu)?;
                    sections.push(
                        (0..nu)
                            .map(|j| Vec3::new(x_val, ys[j], zs[j]))
                            .collect(),
                    );
                }
            }
        }
        2 => {
            // Circular cross-sections: Xf, Yf, [Zf if IB >= 0], Rf (0x432360)
            let _x_hdr = r.next_line()?;
            let xs = r.read_f7_vec(ns)?;
            let _y_hdr = r.next_line()?;
            let yc = r.read_f7_vec(ns)?;
            let zc = if ib >= 0 {
                let _z_hdr = r.next_line()?;
                r.read_f7_vec(ns)?
            } else {
                vec![0.0; ns]
            };
            let _r_hdr = r.next_line()?;
            let rad = r.read_f7_vec(ns)?;

            let theta_total = if zc.first().copied().unwrap_or(0.0).abs() > EPS_GEOM {
                PANSYM_TWO_PI
            } else {
                PANSYM_PI
            };
            let dtheta = if nu > 1 {
                theta_total / ((nu - 1) as f64)
            } else {
                0.0
            };

            for s in 0..ns {
                let mut sec = Vec::with_capacity(nu);
                for j in 0..nu {
                    let th = (j as f64) * dtheta;
                    let y = yc[s] + rad[s] * (th - PANSYM_PI).cos();
                    let z = zc[s] + rad[s] * th.sin();
                    sec.push(Vec3::new(xs[s], y, z));
                }
                sections.push(sec);
            }
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("unsupported fuselage IB={} for NE={}", ib, id),
            ));
        }
    }

    let axial_stations = if ii != 0 && ni != 0 {
        let _hdr = r.next_line()?;
        let st = r.read_f7_vec(ni.unsigned_abs() as usize)?;
        Some((ni, st))
    } else {
        None
    };

    let circ_resample = if ii != 0 && ui != 0 {
        Some((ui, nl))
    } else {
        None
    };

    if ic != 0 {
        let _ic_hdr = r.next_line()?;
        let _ic_vals = r.read_f7_row(6)?;
    }

    let scale = if im != 0 {
        let _im_hdr = r.next_line()?;
        let s = r.read_f7_row(3)?;
        Some(Vec3::new(s[0], s[1], s[2]))
    } else {
        None
    };

    let transform = if ip != 0 {
        let _ip_hdr = r.next_line()?;
        let tf = r.read_f7_row(9)?;
        Some(RigidTransform {
            offset: Vec3::new(tf[0], tf[1], tf[2]),
            pivot: Vec3::new(tf[3], tf[4], tf[5]),
            angles_deg: Vec3::new(tf[6], tf[7], tf[8]),
        })
    } else {
        None
    };

    let _ = DEG_PER_RAD_NATIVE;

    Ok(FuselageElement {
        id,
        name: title.to_string(),
        ib,
        ime,
        ns,
        nu,
        sections,
        axial_stations,
        circ_resample,
        scale,
        transform,
        fin,
        ico,
        ncoe,
    })
}

/// Parse an annular nacelle / shroud card (`IT = 3`, native `0x42f99e`).
fn parse_nacelle_card(
    r: &mut LineReader<'_>,
    title: &str,
    hdr: &[i32],
) -> io::Result<NacelleElement> {
    let id = hdr[0].abs();
    let ib = hdr[2];
    let ns = hdr[3].unsigned_abs().max(2) as usize;
    let nu = hdr[4].unsigned_abs().max(2) as usize;
    let ime = hdr[5];
    let im = hdr[6];
    let ip = hdr[7];
    let ibo = hdr[8];
    let nl = hdr[11].unsigned_abs() as usize;
    let fin = hdr[14];
    let ico = hdr[15];
    let ncoe = [hdr[16], hdr[17], hdr[18]];

    let mut sections: Vec<Vec<Vec3>> = Vec::with_capacity(ns);
    match ib.abs() {
        0 => {
            let _hdr = r.next_line()?;
            for _ in 0..ns {
                let xs = r.read_f7_vec(nu)?;
                let ys = r.read_f7_vec(nu)?;
                let zs = r.read_f7_vec(nu)?;
                sections.push(
                    (0..nu)
                        .map(|j| Vec3::new(xs[j], ys[j], zs[j]))
                        .collect(),
                );
            }
        }
        1 => {
            let _hdr = r.next_line()?;
            let xs = r.read_f7_vec(ns)?;
            let _yz_hdr = r.next_line()?;
            for &x_val in xs.iter().take(ns) {
                let ys = r.read_f7_vec(nu)?;
                let zs = r.read_f7_vec(nu)?;
                sections.push(
                    (0..nu)
                        .map(|j| Vec3::new(x_val, ys[j], zs[j]))
                        .collect(),
                );
            }
        }
        _ => {
            // Circular nacelle cross-sections: X, Yc, [Zc if IB >= 0], R
            let _x_hdr = r.next_line()?;
            let xs = r.read_f7_vec(ns)?;
            let _y_hdr = r.next_line()?;
            let yc = r.read_f7_vec(ns)?;
            let zc = if ib >= 0 {
                let _z_hdr = r.next_line()?;
                r.read_f7_vec(ns)?
            } else {
                vec![0.0; ns]
            };
            let _r_hdr = r.next_line()?;
            let rad = r.read_f7_vec(ns)?;

            let theta_total = if zc.first().copied().unwrap_or(0.0).abs() > EPS_GEOM {
                PANSYM_TWO_PI
            } else {
                PANSYM_PI
            };
            let dtheta = if nu > 1 {
                theta_total / ((nu - 1) as f64)
            } else {
                0.0
            };
            for s in 0..ns {
                let mut sec = Vec::with_capacity(nu);
                for j in 0..nu {
                    let th = (j as f64) * dtheta;
                    let y = yc[s] + rad[s] * (th - PANSYM_PI).cos();
                    let z = zc[s] + rad[s] * th.sin();
                    sec.push(Vec3::new(xs[s], y, z));
                }
                sections.push(sec);
            }
        }
    }

    let scale = if im != 0 {
        let _im_hdr = r.next_line()?;
        let s = r.read_f7_row(3)?;
        Some(Vec3::new(s[0], s[1], s[2]))
    } else {
        None
    };

    let transform = if ip != 0 {
        let _ip_hdr = r.next_line()?;
        let tf = r.read_f7_row(9)?;
        Some(RigidTransform {
            offset: Vec3::new(tf[0], tf[1], tf[2]),
            pivot: Vec3::new(tf[3], tf[4], tf[5]),
            angles_deg: Vec3::new(tf[6], tf[7], tf[8]),
        })
    } else {
        None
    };

    Ok(NacelleElement {
        id,
        name: title.to_string(),
        ib,
        ime,
        ns,
        nu,
        wake_panels: nl,
        sections,
        scale,
        transform,
        fin,
        ico,
        ncoe,
        ibo,
    })
}

/// Parse a jet / propeller slipstream streamtube card (`IT = 4`, native `0x42e065`).
fn parse_jet_card(r: &mut LineReader<'_>, title: &str, hdr: &[i32]) -> io::Result<JetElement> {
    let id = hdr[0].abs();
    let ib = hdr[2];
    let ns_raw = hdr[3];
    let n_axial = ns_raw.unsigned_abs().max(2) as usize;
    let nu_raw = hdr[4].unsigned_abs().max(5) as usize;
    let n_circ = nu_raw.saturating_sub(1).max(4);
    let spline_flag = hdr[5];
    let im = hdr[6];
    let ip = hdr[7];
    let linked_nacelle_id = hdr[15];

    // Header comment line + jet parameter row:
    // `[rho_ratio, jet_velocity, X0, Y0, Z0, R0, length]` (native `0x42e270..0x42e400`)
    let _hdr = r.next_line()?;
    let vals = r.read_f7_row(7)?;
    let rho_ratio = if vals[0] > EPS_GEOM { vals[0] } else { 1.0 };
    let jet_velocity = vals[1];
    let origin = Vec3::new(vals[2], vals[3], vals[4]);
    let radius = vals[5].abs();
    let length = vals[6].abs();

    let axial_stations = if ns_raw < 0 {
        let _st_hdr = r.next_line()?;
        r.read_f7_vec(n_axial + 1)?
    } else {
        Vec::new()
    };

    let contour = if ib == 0 {
        let _c_hdr = r.next_line()?;
        let xs = r.read_f7_vec(nu_raw)?;
        let ys = r.read_f7_vec(nu_raw)?;
        let zs = r.read_f7_vec(nu_raw)?;
        (0..nu_raw)
            .map(|j| Vec3::new(xs[j], ys[j], zs[j]))
            .collect()
    } else {
        Vec::new()
    };

    let mut disk_profile = Vec::new();
    if spline_flag != 0 {
        let _sp_hdr = r.next_line()?;
        let sp = r.read_f7_row(6)?;
        disk_profile.push((sp[0], sp[1]));
        disk_profile.push((sp[2], sp[3]));
        disk_profile.push((sp[4], sp[5]));
    }

    let scale = if im != 0 {
        let _im_hdr = r.next_line()?;
        let s = r.read_f7_row(3)?;
        Some(Vec3::new(s[0], s[1], s[2]))
    } else {
        None
    };

    let transform = if ip != 0 {
        let _ip_hdr = r.next_line()?;
        let tf = r.read_f7_row(9)?;
        Some(RigidTransform {
            offset: Vec3::new(tf[0], tf[1], tf[2]),
            pivot: Vec3::new(tf[3], tf[4], tf[5]),
            angles_deg: Vec3::new(tf[6], tf[7], tf[8]),
        })
    } else {
        None
    };

    Ok(JetElement {
        id,
        name: title.to_string(),
        ib,
        n_axial,
        n_circ,
        linked_nacelle_id,
        rho_ratio,
        jet_velocity,
        origin,
        radius,
        length,
        axial_stations,
        contour,
        disk_profile,
        scale,
        transform,
    })
}
