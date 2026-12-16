//! Trailing-edge wake strip and vortex filament generation.
//!
//! Reconstructs `panel_segment_merge_build` (native `0x427bc1`) and
//! `wake_line_extension_builder` (`0x43f39f`).

use crate::constants::{DEG_PER_RAD_NATIVE, EPS_GEOM};
use crate::geometry::normals::quad_metrics;
use crate::model::{Panel, Strip, StripKind, Vec3, WakeFilament, WakeFilamentKind, WakePanel};

/// Wake network output bundle:
/// `(wake_panels, wake_filaments, strip_wake_links, carry_through_wake_links)`.
pub type WakeNetworkOutput = (
    Vec<WakePanel>,
    Vec<WakeFilament>,
    Vec<Option<(usize, usize)>>,
    Vec<Option<(usize, usize)>>,
);

/// Build trailing wake quadrilateral strips and deduplicated trailing-edge
/// vortex filaments for all lifting strips (`0x427bc1`, `0x43f39f`).
///
/// Returns `(wake_panels, wake_filaments, strip_wake_links)` where
/// `strip_wake_links[strip_idx]` is `Some((left_filament_idx, right_filament_idx))`
/// for each lifting strip (`IME in {1, 2}`).
#[allow(clippy::too_many_arguments)]
pub fn build_wake_network(
    panels: &[Panel],
    strips: &[Strip],
    ref_chord: f64,
    wake_step: f64,
    wake_x_end: f64,
    wake_angle_deg: f64,
    alpha_rad: f64,
    nonlinear_wake: bool,
) -> WakeNetworkOutput {
    let wake_panel_len = if ref_chord.abs() > EPS_GEOM {
        ref_chord * 100.0
    } else {
        100.0
    };
    let far_ext = if ref_chord.abs() > EPS_GEOM {
        ref_chord * 10.0
    } else {
        10.0
    };

    let gamma = wake_angle_deg / DEG_PER_RAD_NATIVE + alpha_rad;
    let dir = Vec3::new(gamma.cos(), gamma.sin(), 0.0);

    let mut wake_panels = Vec::new();
    let mut filaments: Vec<WakeFilament> = Vec::new();
    let mut links: Vec<Option<(usize, usize)>> = vec![None; strips.len()];
    let mut ct_links: Vec<Option<(usize, usize)>> = vec![None; strips.len()];

    for (s_idx, strip) in strips.iter().enumerate() {
        if strip.kind == StripKind::NonLifting || strip.panel_count == 0 {
            continue;
        }
        // In a closed wing strip (IME=1), panels 0..M-1 are upper (LE->TE) and
        // panels M..2M-1 are lower (LE->TE); both share the trailing edge at
        // the last panel's rear edge (P2 = inboard TE, P3 = outboard TE).
        let te_panel = &panels[strip.panel_start + strip.panel_count - 1];
        let p2 = te_panel.corners[2]; // inboard TE
        let p3 = te_panel.corners[3]; // outboard TE

        // 1. Wake quadrilateral panels marching in +X (0x427c21)
        let nl = strip.wake_panel_count.max(1);
        for w in 0..nl {
            let x0 = (w as f64) * wake_panel_len;
            let x1 = ((w + 1) as f64) * wake_panel_len;
            let corners = [
                Vec3::new(p2.x + x0, p2.y, p2.z),
                Vec3::new(p3.x + x0, p3.y, p3.z),
                Vec3::new(p2.x + x1, p2.y, p2.z),
                Vec3::new(p3.x + x1, p3.y, p3.z),
            ];
            let m = quad_metrics(&corners);
            wake_panels.push(WakePanel {
                corners,
                centroid: m.centroid,
                normal: m.normal,
                area: m.area,
                strip_idx: s_idx,
            });
        }

        // 2. Trailing-edge vortex filaments, deduplicated by seed within 1e-5 (0x428d1c)
        let fil_kind = if nonlinear_wake {
            WakeFilamentKind::Free
        } else {
            WakeFilamentKind::Rigid
        };
        let left_id = find_or_create_filament(
            &mut filaments,
            p2,
            s_idx,
            fil_kind,
            dir,
            wake_step,
            wake_x_end,
            far_ext,
            nonlinear_wake,
        );
        let right_id = find_or_create_filament(
            &mut filaments,
            p3,
            s_idx,
            fil_kind,
            dir,
            wake_step,
            wake_x_end,
            far_ext,
            nonlinear_wake,
        );
        links[s_idx] = Some((left_id, right_id));

        // 3. Wing-body carry-through wake filaments (native 0x429dbd..0x42a964):
        //    the fuselage-skin TE corner deduplicates against the wing root's TE
        //    filament so their opposite-sign contributions cancel identically.
        if let Some(ref ct_quads) = strip.carry_through_quads {
            if let Some(ct_te) = ct_quads.last() {
                let left_kind = if strip.is_mirrored {
                    WakeFilamentKind::CarryOutboard
                } else {
                    WakeFilamentKind::FirstSegLocked
                };
                let right_kind = if strip.is_mirrored {
                    WakeFilamentKind::FirstSegLocked
                } else {
                    WakeFilamentKind::CarryOutboard
                };
                let ct_left = find_or_create_filament(
                    &mut filaments,
                    ct_te[2],
                    s_idx,
                    left_kind,
                    dir,
                    wake_step,
                    wake_x_end,
                    far_ext,
                    nonlinear_wake,
                );
                let ct_right = find_or_create_filament(
                    &mut filaments,
                    ct_te[3],
                    s_idx,
                    right_kind,
                    dir,
                    wake_step,
                    wake_x_end,
                    far_ext,
                    nonlinear_wake,
                );
                ct_links[s_idx] = Some((ct_left, ct_right));
            }
        }
    }

    (wake_panels, filaments, links, ct_links)
}

#[allow(clippy::too_many_arguments)]
fn find_or_create_filament(
    filaments: &mut Vec<WakeFilament>,
    seed: Vec3,
    strip_idx: usize,
    kind: WakeFilamentKind,
    dir: Vec3,
    wake_step: f64,
    wake_x_end: f64,
    far_ext: f64,
    nonlinear_wake: bool,
) -> usize {
    for (idx, fil) in filaments.iter().enumerate() {
        let p0 = fil.points[0];
        if (p0.x - seed.x).abs() < EPS_GEOM
            && (p0.y - seed.y).abs() < EPS_GEOM
            && (p0.z - seed.z).abs() < EPS_GEOM
        {
            return idx;
        }
    }

    let mut pts = Vec::new();
    pts.push(seed);
    if !nonlinear_wake {
        // Mode 1 (linear fixed wake): single semi-infinite ray segment of length 10*Bk (0x43f39f)
        pts.push(seed.add(dir.scale(far_ext)));
    } else {
        // Discretized near wake: 4 fine steps (0.25*dp), then dp until x > xend, plus far segment
        let mut cur = seed;
        let dp = if wake_step > EPS_GEOM { wake_step } else { 1.0 };
        let mut step_num = 1usize;
        while cur.x <= wake_x_end && step_num < 200 {
            let ds = if step_num <= 4 { 0.25 * dp } else { dp };
            cur = cur.add(dir.scale(ds));
            pts.push(cur);
            step_num += 1;
        }
        pts.push(cur.add(dir.scale(far_ext)));
    }

    let id = filaments.len();
    filaments.push(WakeFilament {
        points: pts,
        strip_idx,
        kind,
        sync_source_idx: None,
    });
    id
}
