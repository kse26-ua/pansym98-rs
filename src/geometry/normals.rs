//! Quadrilateral panel centroid, area, and outward unit normal computation.
//!
//! Reconstructs `quad_panel_normal_engine` (native `0x4338c5`) and
//! `panel_normal_fill_pass` (native `0x433ad2`).

use crate::model::{Panel, Strip, StripKind, Vec3};

/// Computed geometric invariants for a single quadrilateral panel.
#[derive(Debug, Clone, Copy)]
pub struct QuadMetrics {
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f64,
    pub chord_len: f64,
    pub span_len: f64,
}

/// Compute centroid, mid-edge lengths, area, and unit normal for a panel whose
/// 4 corners are ordered `(P0, P1, P2, P3)` = `(inboard-front, outboard-front,
/// inboard-rear, outboard-rear)` (`quad_panel_normal_engine`, native `0x4338c5`).
///
/// Native `panel_normal_fill_pass` (`0x433ad2`) passes `(q1, q2, q3, q4) =
/// (P1, P0, P3, P2)` into `0x4338c5`, which computes:
/// - `centroid = 0.25 * (P0 + P1 + P2 + P3)`
/// - `d1 = 0.5 * ((P2 + P3) - (P0 + P1))` (chordwise, front -> rear)
/// - `d2 = 0.5 * ((P0 + P2) - (P1 + P3))` (spanwise, outboard -> inboard)
/// - `v = d1 x d2`, `area = |v|`, `normal = v / area`
pub fn quad_metrics(corners: &[Vec3; 4]) -> QuadMetrics {
    let [p0, p1, p2, p3] = *corners;
    let centroid = p0.add(p1).add(p2).add(p3).scale(0.25);

    let d1 = p2.add(p3).sub(p0.add(p1)).scale(0.5);
    let d2 = p0.add(p2).sub(p1.add(p3)).scale(0.5);

    let chord_len = d1.norm();
    let span_len = d2.norm();

    let v = d1.cross(d2);
    let area = v.norm();
    let normal = if area > 1e-15 {
        v.scale(1.0 / area)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };

    QuadMetrics {
        centroid,
        normal,
        area,
        chord_len,
        span_len,
    }
}

/// Recompute centroids, areas, and outward unit normals for all panels
/// (`panel_normal_fill_pass`, native `0x433ad2`).
///
/// For closed lifting wing strips (`IME == 1`), lower-surface panels
/// (`2 * (local_idx + 1) > strip.panel_count`) have their normal negated so
/// every panel normal points outward from the solid wing volume (`0x433c0a`).
pub fn recompute_all_normals(panels: &mut [Panel], strips: &[Strip]) {
    for strip in strips {
        let start = strip.panel_start;
        let count = strip.panel_count;
        for local in 0..count {
            let p = &mut panels[start + local];
            let m = quad_metrics(&p.corners);
            let flip = strip.kind == StripKind::LiftingClosed && (2 * (local + 1) > count);
            p.centroid = m.centroid;
            p.normal = if flip { m.normal.scale(-1.0) } else { m.normal };
            p.area = m.area;
            p.chord_len = m.chord_len;
            p.span_len = m.span_len;
            p.is_lower_surface = flip;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_square_in_xz_plane_has_upward_normal() {
        // Inboard Z=0, outboard Z=1; front X=0, rear X=1
        let corners = [
            Vec3::new(0.0, 0.0, 0.0), // P0 inboard-front
            Vec3::new(0.0, 0.0, 1.0), // P1 outboard-front
            Vec3::new(1.0, 0.0, 0.0), // P2 inboard-rear
            Vec3::new(1.0, 0.0, 1.0), // P3 outboard-rear
        ];
        let m = quad_metrics(&corners);
        assert!((m.area - 1.0).abs() < 1e-14);
        assert!((m.normal.x).abs() < 1e-14);
        assert!((m.normal.y - 1.0).abs() < 1e-14);
        assert!((m.normal.z).abs() < 1e-14);
    }
}
