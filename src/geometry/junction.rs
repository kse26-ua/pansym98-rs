//! Exact 3D wing-fuselage junction intersection and fuselage panel splitting (`ICO != 0`).
//!
//! Reconstructs `panel_geometry_process` (native `FUN_0043b8a1`, `0x43b8a1..0x43e5b2`)
//! and `ray_block_intersect_scan` (`0x44400f`):
//!
//! When a fuselage (`IT = 1`) and a wing (`IT = 2`) are coupled via `ICO > 0`
//! and `NCOE(1..3)`, the junction is resolved in **3D global coordinates** after
//! each element's local scaling (`IM`) and rigid shift/rotation (`IP`):
//!
//! 1. **3D Wing-Root Ray Intersection:** For every chordwise station `k = 0..=M`
//!    on both the upper and lower surfaces of the wing, the spanwise ray from
//!    the inboard defining section (`sec[0]`, inside the fuselage) to the next
//!    outboard section (`sec[1]`, outside the fuselage) is intersected with the
//!    fuselage skin `z_fus(x, y)`. This yields the exact 3D upper and lower
//!    junction curves `Q_up[0..=M]` and `Q_lo[0..=M]`, which replace the wing's
//!    inboard section prior to spanwise `span_fractions` interpolation.
//! 2. **Fuselage Open-Window Splitting:** Fuselage axial stations strictly inside
//!    `(x_le, x_te)` are replaced by `M + 1` junction rings aligned with the wing
//!    root chord. Each junction ring is split into two open arcs separated by the
//!    wing airfoil thickness:
//!    - a **lower arc** (`n_bot` panels) marching along the fuselage skin from the
//!      bottom symmetry line (`z = 0`) up to `Q_lo[k]`, and
//!    - an **upper arc** (`n_top` panels, `n_bot + n_top = N_circ`) marching from
//!      `Q_up[k]` up to the top symmetry line (`z = 0`).
//!
//!    No fuselage panels are emitted across the gap `(Q_lo[k], Q_up[k])` inside
//!    the airfoil thickness, matching the open wing-root cutout of `Pansym98.exe`.

use crate::constants::EPS_GEOM;
use crate::model::Vec3;

/// One fuselage cross-section ring, either continuous (outside a wing junction)
/// or split into lower + upper arcs around a wing-root cutout (`Q_lo .. Q_up`).
#[derive(Debug, Clone)]
pub enum FuselageRing {
    /// Unsplit continuous ring with `n_circ + 1` points from bottom (`z=0`) to top (`z=0`).
    Closed(Vec<Vec3>),
    /// Split junction ring: `lower` has `n_bot + 1` points (`bottom -> Q_lo`),
    /// `upper` has `n_top + 1` points (`Q_up -> top`), with `n_bot + n_top == n_circ`.
    Split { lower: Vec<Vec3>, upper: Vec<Vec3> },
}

impl FuselageRing {
    /// Number of circumferential panels (`N_circ`) represented by this ring.
    pub fn panel_count(&self) -> usize {
        match self {
            FuselageRing::Closed(pts) => pts.len().saturating_sub(1),
            FuselageRing::Split { lower, upper } => {
                lower.len().saturating_sub(1) + upper.len().saturating_sub(1)
            }
        }
    }

    /// Return the pair of circumferential endpoints `(p_lo, p_hi)` for panel `j in 0..N_circ`
    /// along this ring (`p_lo` nearer the bottom symmetry line, `p_hi` nearer the top).
    pub fn panel_edge(&self, j: usize) -> (Vec3, Vec3) {
        match self {
            FuselageRing::Closed(pts) => (pts[j], pts[j + 1]),
            FuselageRing::Split { lower, upper } => {
                let n_bot = lower.len() - 1;
                if j < n_bot {
                    (lower[j], lower[j + 1])
                } else {
                    let k = j - n_bot;
                    (upper[k], upper[k + 1])
                }
            }
        }
    }

    /// Representative axial `X` coordinate of the ring (bottom symmetry point).
    pub fn x_ref(&self) -> f64 {
        match self {
            FuselageRing::Closed(pts) => pts[0].x,
            FuselageRing::Split { lower, .. } => lower[0].x,
        }
    }
}

/// 3D wing defining section split into upper (`0..=m`, LE->TE) and lower
/// (`0..=m`, LE->TE) chordwise curves.
#[derive(Debug, Clone)]
pub struct WingSection3D {
    pub upper: Vec<Vec3>,
    pub lower: Vec<Vec3>,
}

/// Intersect a 3D wing (`wing_secs[0]` inside fuselage -> `wing_secs[1]` outside)
/// against a fuselage surface (`fus_base_rings`, unsplit 3D rings ordered in `+X`).
///
/// Updates `wing_secs[0]` in place to lie exactly on the fuselage skin, and
/// replaces fuselage rings inside `[x_le, x_te]` in `fus_rings` with open-window
/// split junction rings (`FuselageRing::Split`).
/// Returns `true` if a valid wing-fuselage intersection was found and applied.
pub fn apply_wing_fuselage_junction(
    fus_base_rings: &[Vec<Vec3>],
    fus_rings: &mut Vec<FuselageRing>,
    wing_secs: &mut [WingSection3D],
) -> bool {
    if fus_base_rings.len() < 2 || wing_secs.len() < 2 {
        return false;
    }

    let m_pts = wing_secs[0].upper.len();
    if m_pts < 2 || wing_secs[0].lower.len() != m_pts || wing_secs[1].upper.len() != m_pts {
        return false;
    }

    // 1. Intersect every upper and lower spanwise ray (sec[0] -> sec[1]) with the fuselage skin
    let mut q_up = Vec::with_capacity(m_pts);
    let mut q_lo = Vec::with_capacity(m_pts);
    let mut any_hit = false;

    for k in 0..m_pts {
        let (pt_u, hit_u) = intersect_ray_with_fuselage(
            fus_base_rings,
            wing_secs[0].upper[k],
            wing_secs[1].upper[k],
        );
        let (pt_l, hit_l) = intersect_ray_with_fuselage(
            fus_base_rings,
            wing_secs[0].lower[k],
            wing_secs[1].lower[k],
        );
        any_hit |= hit_u || hit_l;
        q_up.push(pt_u);
        q_lo.push(pt_l);
    }

    if !any_hit {
        return false;
    }

    // Snap leading-edge point so upper[0] == lower[0] exactly
    let le_mid = q_up[0].add(q_lo[0]).scale(0.5);
    q_up[0] = le_mid;
    q_lo[0] = le_mid;

    // Update wing root defining section to the exact 3D junction curve
    wing_secs[0].upper = q_up.clone();
    wing_secs[0].lower = q_lo.clone();

    // 2. Build open-window split rings on the fuselage aligned with the wing root chord
    let n_circ = fus_rings
        .first()
        .map(|r| r.panel_count())
        .unwrap_or(fus_base_rings[0].len().saturating_sub(1));
    if n_circ < 2 {
        return true;
    }

    // Choose split panel count `n_bot` from the relative arc-length fraction at mid-chord
    // so lower and upper fuselage arcs keep balanced panel aspect ratios (matches 0x43b8a1)
    let mid_k = m_pts / 2;
    let mid_ring = slice_fuselage_at_x(fus_base_rings, 0.5 * (q_lo[mid_k].x + q_up[mid_k].x));
    let (s_bot_mid, s_top_mid) = split_arc_lengths(&mid_ring, q_lo[mid_k].y, q_up[mid_k].y);
    let total_open = (s_bot_mid + s_top_mid).max(EPS_GEOM);
    let n_bot = ((s_bot_mid / total_open) * (n_circ as f64)).round() as usize;
    let n_bot = n_bot.clamp(1, n_circ - 1);
    let n_top = n_circ - n_bot;

    let mut junction_rings: Vec<FuselageRing> = Vec::with_capacity(m_pts);
    for k in 0..m_pts {
        let ring_lo = slice_fuselage_at_x(fus_base_rings, q_lo[k].x);
        let ring_up = slice_fuselage_at_x(fus_base_rings, q_up[k].x);

        let lower = build_lower_arc(&ring_lo, q_lo[k], n_bot);
        let upper = build_upper_arc(&ring_up, q_up[k], n_top);
        junction_rings.push(FuselageRing::Split { lower, upper });
    }

    // Splice junction rings into `fus_rings`, replacing any existing rings inside [x_start, x_end]
    let x_start = q_up[0].x.min(q_lo[0].x);
    let x_end = q_up[m_pts - 1].x.max(q_lo[m_pts - 1].x);

    let mut merged: Vec<FuselageRing> = Vec::with_capacity(fus_rings.len() + m_pts);
    for r in fus_rings.iter() {
        if r.x_ref() < x_start - 1.0e-4 {
            merged.push(r.clone());
        }
    }
    for jr in junction_rings {
        merged.push(jr);
    }
    for r in fus_rings.iter() {
        if r.x_ref() > x_end + 1.0e-4 {
            merged.push(r.clone());
        }
    }
    *fus_rings = merged;
    true
}

/// Intersect the segment `p_in -> p_out` with the fuselage surface defined by
/// `fus_base_rings` using bisection on `z_ray(t) - z_skin(x(t), y(t)) = 0`.
fn intersect_ray_with_fuselage(
    fus_base_rings: &[Vec<Vec3>],
    p_in: Vec3,
    p_out: Vec3,
) -> (Vec3, bool) {
    let z_skin_in = fuselage_skin_z(fus_base_rings, p_in.x, p_in.y);
    if p_in.z.abs() >= z_skin_in {
        return (p_in, false);
    }
    let z_skin_out = fuselage_skin_z(fus_base_rings, p_out.x, p_out.y);
    if p_out.z.abs() <= z_skin_out {
        return (p_out, false);
    }

    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    for _ in 0..48 {
        let t = 0.5 * (t_lo + t_hi);
        let p = lerp3(p_in, p_out, t);
        let z_skin = fuselage_skin_z(fus_base_rings, p.x, p.y);
        if p.z.abs() < z_skin {
            t_lo = t;
        } else {
            t_hi = t;
        }
    }
    let t = 0.5 * (t_lo + t_hi);
    (lerp3(p_in, p_out, t), true)
}

/// Interpolate a full fuselage cross-section ring at axial coordinate `xq`.
fn slice_fuselage_at_x(rings: &[Vec<Vec3>], xq: f64) -> Vec<Vec3> {
    let ns = rings.len();
    let nu = rings[0].len();
    if xq <= rings[0][0].x {
        return rings[0].clone();
    }
    if xq >= rings[ns - 1][0].x {
        return rings[ns - 1].clone();
    }
    let mut s = 0;
    while s + 1 < ns && rings[s + 1][0].x < xq {
        s += 1;
    }
    let dx = (rings[s + 1][0].x - rings[s][0].x).max(1.0e-12);
    let t = ((xq - rings[s][0].x) / dx).clamp(0.0, 1.0);
    (0..nu)
        .map(|j| lerp3(rings[s][j], rings[s + 1][j], t))
        .collect()
}

/// Evaluate the outer fuselage half-width `z_skin(x, y) >= 0`.
fn fuselage_skin_z(rings: &[Vec<Vec3>], x: f64, y: f64) -> f64 {
    let ring = slice_fuselage_at_x(rings, x);
    section_z_at_y(&ring, y)
}

/// Evaluate `|z(y)|` along a single bottom->top cross-section polyline.
fn section_z_at_y(sec: &[Vec3], y: f64) -> f64 {
    if sec.is_empty() {
        return 0.0;
    }
    if sec.len() == 1 {
        return sec[0].z.abs();
    }
    // Check if y is outside the vertical extent of this ring
    let y_min = sec.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let y_max = sec.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
    if y < y_min || y > y_max {
        return 0.0;
    }
    for j in 0..(sec.len() - 1) {
        let y0 = sec[j].y;
        let y1 = sec[j + 1].y;
        if (y0 <= y && y <= y1) || (y1 <= y && y <= y0) {
            let dy = y1 - y0;
            if dy.abs() < 1.0e-12 {
                return sec[j].z.abs().max(sec[j + 1].z.abs());
            }
            let t = ((y - y0) / dy).clamp(0.0, 1.0);
            return (sec[j].z + t * (sec[j + 1].z - sec[j].z)).abs();
        }
    }
    0.0
}

/// Compute approximate arc lengths of the lower (`bottom -> y_lo`) and upper
/// (`y_up -> top`) fuselage skin segments on a cross-section ring.
fn split_arc_lengths(ring: &[Vec3], y_lo: f64, y_up: f64) -> (f64, f64) {
    let mut s_bot = 0.0;
    let mut s_top = 0.0;
    for j in 0..(ring.len() - 1) {
        let p0 = ring[j];
        let p1 = ring[j + 1];
        let seg_len = (p1.y - p0.y).hypot(p1.z - p0.z);
        if p1.y <= y_lo {
            s_bot += seg_len;
        } else if p0.y < y_lo && y_lo < p1.y {
            let frac = ((y_lo - p0.y) / (p1.y - p0.y)).clamp(0.0, 1.0);
            s_bot += seg_len * frac;
        }
        if p0.y >= y_up {
            s_top += seg_len;
        } else if p0.y < y_up && y_up < p1.y {
            let frac = ((p1.y - y_up) / (p1.y - p0.y)).clamp(0.0, 1.0);
            s_top += seg_len * frac;
        }
    }
    (s_bot, s_top)
}

/// Extract the lower fuselage arc from `ring[0]` (bottom symmetry line) up to
/// `q_lo`, then resample uniformly by arc length into `n_bot + 1` nodes.
fn build_lower_arc(ring: &[Vec3], q_lo: Vec3, n_bot: usize) -> Vec<Vec3> {
    let mut poly = Vec::with_capacity(ring.len() + 1);
    let x_plane = q_lo.x;
    for &p in ring {
        if p.y < q_lo.y - 1.0e-5 {
            poly.push(Vec3::new(x_plane, p.y, p.z));
        } else {
            break;
        }
    }
    if poly.is_empty() {
        poly.push(Vec3::new(x_plane, ring[0].y, ring[0].z));
    }
    poly.push(q_lo);
    resample_arc_uniform(&poly, n_bot + 1)
}

/// Extract the upper fuselage arc from `q_up` up to `ring[last]` (top symmetry
/// line), then resample uniformly by arc length into `n_top + 1` nodes.
fn build_upper_arc(ring: &[Vec3], q_up: Vec3, n_top: usize) -> Vec<Vec3> {
    let mut poly = Vec::with_capacity(ring.len() + 1);
    let x_plane = q_up.x;
    poly.push(q_up);
    for &p in ring {
        if p.y > q_up.y + 1.0e-5 {
            poly.push(Vec3::new(x_plane, p.y, p.z));
        }
    }
    let last = *ring.last().expect("non-empty ring");
    if poly.len() < 2 {
        poly.push(Vec3::new(x_plane, last.y, last.z));
    }
    resample_arc_uniform(&poly, n_top + 1)
}

/// Resample a 3D polyline uniformly by cumulative arc length into `target_n` points.
fn resample_arc_uniform(pts: &[Vec3], target_n: usize) -> Vec<Vec3> {
    let n = pts.len();
    if n < 2 || target_n < 2 {
        return pts.to_vec();
    }
    let mut s = vec![0.0_f64; n];
    for i in 1..n {
        s[i] = s[i - 1] + pts[i].sub(pts[i - 1]).norm();
    }
    let total = s[n - 1];
    if total <= EPS_GEOM {
        return vec![pts[0]; target_n];
    }
    let mut out = Vec::with_capacity(target_n);
    for k in 0..target_n {
        let sq = total * (k as f64) / ((target_n - 1) as f64);
        let mut idx = 0;
        while idx + 2 < n && s[idx + 1] < sq {
            idx += 1;
        }
        let ds = (s[idx + 1] - s[idx]).max(1.0e-12);
        let t = ((sq - s[idx]) / ds).clamp(0.0, 1.0);
        out.push(lerp3(pts[idx], pts[idx + 1], t));
    }
    out
}

/// Decimate closely spaced duplicate points (`ds^2 < 1e-5`) along a 3D polyline
/// and resample uniformly by cumulative arc length (`decimate_and_resample_curve`,
/// native `0x42acaa`).
pub fn decimate_and_resample_curve(pts: &[Vec3], target_n: usize) -> Vec<Vec3> {
    if pts.len() < 2 || target_n < 2 {
        return pts.to_vec();
    }
    let mut decimated = Vec::with_capacity(pts.len());
    decimated.push(pts[0]);
    for &p in &pts[1..pts.len() - 1] {
        let d = p.sub(*decimated.last().expect("non-empty"));
        if d.norm_sq() >= 1.0e-10 {
            decimated.push(p);
        }
    }
    decimated.push(*pts.last().expect("non-empty"));
    resample_arc_uniform(&decimated, target_n)
}

/// Intersect a secondary wing root (`target_secs[0] -> target_secs[1]`) against a
/// primary host wing surface (`host_quads`), updating `target_secs[0]` to lie on
/// the host wing skin (`row_splice_kind2`, native `0x435e68`).
///
/// Used when `IT_host == 2 && IT_target == 2` via `ICO` (e.g., T-tail stabilizer
/// intersecting a vertical fin, or winglet/pylon intersecting a wing).
/// Returns `true` if any ray hit the host wing surface.
pub fn apply_wing_wing_junction(
    host_quads: &[[Vec3; 4]],
    target_secs: &mut [WingSection3D],
) -> bool {
    if host_quads.is_empty() || target_secs.len() < 2 {
        return false;
    }
    let m_pts = target_secs[0].upper.len();
    if m_pts < 2
        || target_secs[0].lower.len() != m_pts
        || target_secs[1].upper.len() != m_pts
        || target_secs[1].lower.len() != m_pts
    {
        return false;
    }

    let mut q_up = Vec::with_capacity(m_pts);
    let mut q_lo = Vec::with_capacity(m_pts);
    let mut any_hit = false;

    for k in 0..m_pts {
        let (pu, hu) = intersect_segment_with_quads(
            host_quads,
            target_secs[0].upper[k],
            target_secs[1].upper[k],
        );
        let (pl, hl) = intersect_segment_with_quads(
            host_quads,
            target_secs[0].lower[k],
            target_secs[1].lower[k],
        );
        any_hit |= hu || hl;
        q_up.push(pu);
        q_lo.push(pl);
    }

    if !any_hit {
        return false;
    }

    let le_mid = q_up[0].add(q_lo[0]).scale(0.5);
    q_up[0] = le_mid;
    q_lo[0] = le_mid;
    target_secs[0].upper = q_up;
    target_secs[0].lower = q_lo;
    true
}

/// Möller–Trumbore ray-quad intersection along segment `p0 -> p1` (`t in [0, 1]`),
/// returning the closest hit to `p1` (outermost surface exit) or `p0` if no hit.
fn intersect_segment_with_quads(quads: &[[Vec3; 4]], p0: Vec3, p1: Vec3) -> (Vec3, bool) {
    let dir = p1.sub(p0);
    let mut best_t: Option<f64> = None;
    for q in quads {
        for (a, b, c) in [(q[0], q[1], q[3]), (q[0], q[3], q[2])] {
            if let Some(t) = ray_triangle_t(p0, dir, a, b, c) {
                if (0.0..=1.0).contains(&t) {
                    best_t = Some(best_t.map_or(t, |cur: f64| cur.max(t)));
                }
            }
        }
    }
    match best_t {
        Some(t) => (lerp3(p0, p1, t), true),
        None => (p0, false),
    }
}

fn ray_triangle_t(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f64> {
    let e1 = v1.sub(v0);
    let e2 = v2.sub(v0);
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1.0e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig.sub(v0);
    let u = f * s.dot(h);
    if !(-1.0e-6..=1.0 + 1.0e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1.0e-6 || u + v > 1.0 + 1.0e-6 {
        return None;
    }
    let t = f * e2.dot(q);
    Some(t)
}

#[inline]
fn lerp3(a: Vec3, b: Vec3, t: f64) -> Vec3 {
    Vec3::new(
        a.x + t * (b.x - a.x),
        a.y + t * (b.y - a.y),
        a.z + t * (b.z - a.z),
    )
}
