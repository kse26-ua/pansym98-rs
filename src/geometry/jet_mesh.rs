//! Nacelle (`IT = 3`) and jet / propeller slipstream streamtube (`IT = 4`)
//! 3D mesh builders.
//!
//! Reconstructs:
//! - `point_row_interpolation_driver` (native `0x42f99e`) — `IT = 3` annular nacelle/duct;
//! - `geometry_record_writer` (native `0x42e065`) — `IT = 4` jet/slipstream streamtube;
//! - `scan_aux_flag_rows` (`0x43a8c4`) & `network_record_strip_fill` (`0x43e5b2`);
//! - `panel_normal_recompute_loop` (`0x43eea6`) — jet surface centroids, areas, and normals.

use crate::constants::{EPS_GEOM, PANSYM_PI, PANSYM_TWO_PI};
use crate::geometry::normals::quad_metrics;
use crate::geometry::transform::{apply_rigid_transform, scale_point};
use crate::model::{
    JetElement, JetPanel, JetStreamtubeMesh, NacelleElement, Panel, Strip, StripKind, Vec3,
};

/// Commit an `IT = 3` nacelle / annular shroud element into the aircraft panel mesh
/// (`point_row_interpolation_driver`, native `0x42f99e`).
pub fn commit_nacelle_element(
    nac: &NacelleElement,
    out_panels: &mut Vec<Panel>,
    out_strips: &mut Vec<Strip>,
) {
    if nac.sections.len() < 2 {
        return;
    }
    let mut rings = nac.sections.clone();
    if let Some(s) = nac.scale {
        for ring in &mut rings {
            for pt in ring {
                *pt = scale_point(*pt, s);
            }
        }
    }
    if let Some(ref tf) = nac.transform {
        for ring in &mut rings {
            for pt in ring {
                *pt = apply_rigid_transform(*pt, tf);
            }
        }
    }

    let n_circ = rings[0].len().saturating_sub(1);
    if n_circ == 0 {
        return;
    }

    let strip_kind = match nac.ime {
        1 => StripKind::LiftingClosed,
        2 => StripKind::LiftingThin,
        _ => StripKind::NonLifting,
    };

    for s in 0..rings.len() - 1 {
        let strip_idx = out_strips.len();
        let panel_start = out_panels.len();
        for j in 0..n_circ {
            let f_lo = rings[s][j];
            let f_hi = rings[s][j + 1];
            let r_lo = rings[s + 1][j];
            let r_hi = rings[s + 1][j + 1];
            let corners = [f_hi, f_lo, r_hi, r_lo];
            out_panels.push(Panel {
                corners,
                centroid: Vec3::default(),
                normal: Vec3::new(0.0, 1.0, 0.0),
                area: 0.0,
                chord_len: 0.0,
                span_len: 0.0,
                strip_idx,
                local_idx: j,
                is_lower_surface: false,
            });
        }
        out_strips.push(Strip {
            id: strip_idx + 1,
            element_id: nac.id,
            kind: strip_kind,
            kgss: if strip_kind == StripKind::NonLifting {
                3
            } else {
                1
            },
            wake_panel_count: if strip_kind == StripKind::NonLifting {
                0
            } else {
                nac.wake_panels
            },
            panel_start,
            panel_count: n_circ,
            strip_area: 0.0,
            chord: 0.0,
            te_mid: Vec3::default(),
            le_mid: Vec3::default(),
            nbl_ref_pt: Vec3::default(),
            local_moment_origin: Vec3::default(),
            span_width: 0.0,
            is_mirrored: false,
            fin: nac.fin,
            ibo: nac.ibo,
            carry_through_quads: None,
        });
    }
}

/// Build an initial cylindrical/prismatic `IT = 4` jet or propeller slipstream
/// streamtube mesh (`geometry_record_writer`, native `0x42e065`).
pub fn build_jet_streamtube(jet: &JetElement, symmetry: i32) -> JetStreamtubeMesh {
    let n_ax = jet.n_axial.max(2);
    let n_circ = jet.n_circ.max(4);
    let len = if jet.length.abs() > EPS_GEOM {
        jet.length.abs()
    } else {
        5.0
    };
    let rad = if jet.radius.abs() > EPS_GEOM {
        jet.radius.abs()
    } else {
        0.25
    };

    // Axial stations in [0, len]
    let x_fracs: Vec<f64> = if jet.axial_stations.len() == n_ax + 1 {
        let t0 = jet.axial_stations[0];
        let span = (jet.axial_stations[n_ax] - t0).max(EPS_GEOM);
        jet.axial_stations
            .iter()
            .map(|&v| (v - t0) / span)
            .collect()
    } else {
        (0..=n_ax)
            .map(|i| (i as f64) / (n_ax as f64))
            .collect()
    };

    // Initial nozzle contour ring (`n_circ + 1` points)
    let mut ring0: Vec<Vec3> = if jet.ib == 0 && jet.contour.len() >= 2 {
        jet.contour.clone()
    } else {
        // Circular nozzle contour: half-circle [0, pi] if on Z=0 symmetry plane with suM>0, else full 2*pi
        let on_sym = symmetry > 0 && jet.origin.z.abs() < EPS_GEOM;
        let theta_span = if on_sym { PANSYM_PI } else { PANSYM_TWO_PI };
        (0..=n_circ)
            .map(|j| {
                let th = theta_span * (j as f64) / (n_circ as f64);
                let y = jet.origin.y + rad * (th - PANSYM_PI).cos();
                let z = jet.origin.z + rad * th.sin();
                Vec3::new(jet.origin.x, y, z)
            })
            .collect()
    };

    let actual_circ = ring0.len().saturating_sub(1).max(1);
    let mut nodes: Vec<Vec<Vec3>> = Vec::with_capacity(n_ax + 1);
    for &frac in &x_fracs {
        let dx = frac * len;
        let ring: Vec<Vec3> = ring0
            .iter()
            .map(|&p| Vec3::new(p.x + dx, p.y, p.z))
            .collect();
        nodes.push(ring);
    }

    // Apply optional IM scale and IP rigid transform (`0x42e065`)
    if let Some(s) = jet.scale {
        for ring in &mut nodes {
            for pt in ring {
                *pt = scale_point(*pt, s);
            }
        }
        for pt in &mut ring0 {
            *pt = scale_point(*pt, s);
        }
    }
    if let Some(ref tf) = jet.transform {
        for ring in &mut nodes {
            for pt in ring {
                *pt = apply_rigid_transform(*pt, tf);
            }
        }
    }

    let origin = if let Some(ref tf) = jet.transform {
        apply_rigid_transform(jet.origin, tf)
    } else {
        jet.origin
    };

    let mut mesh = JetStreamtubeMesh {
        element_id: jet.id,
        n_axial: n_ax,
        n_circ: actual_circ,
        rho_ratio: if jet.rho_ratio > EPS_GEOM {
            jet.rho_ratio
        } else {
            1.0
        },
        jet_velocity: jet.jet_velocity,
        origin,
        radius: rad,
        axis: Vec3::new(1.0, 0.0, 0.0),
        nodes,
        panels: Vec::with_capacity(n_ax * actual_circ),
        disk_strengths: vec![0.0; actual_circ],
    };
    recompute_jet_panels(&mut mesh);
    mesh
}

/// Rebuild `JetStreamtubeMesh::panels` centroids, areas, and outward normals from
/// `nodes` (`panel_normal_recompute_loop`, native `0x43eea6`).
pub fn recompute_jet_panels(jet: &mut JetStreamtubeMesh) {
    let old_panels = jet.panels.clone();
    jet.panels.clear();
    let n_ax = jet.nodes.len().saturating_sub(1);
    if n_ax == 0 {
        return;
    }
    let n_circ = jet.nodes[0].len().saturating_sub(1);
    jet.n_axial = n_ax;
    jet.n_circ = n_circ;

    for i in 0..n_ax {
        for j in 0..n_circ {
            let f_lo = jet.nodes[i][j];
            let f_hi = jet.nodes[i][j + 1];
            let r_lo = jet.nodes[i + 1][j];
            let r_hi = jet.nodes[i + 1][j + 1];
            let corners = [f_hi, f_lo, r_hi, r_lo];
            let m = quad_metrics(&corners);
            let idx = i * n_circ + j;
            let (lambda, mu, carry) = old_panels
                .get(idx)
                .map(|p| (p.lambda, p.mu, p.carry))
                .unwrap_or((0.0, 0.0, 0.0));
            jet.panels.push(JetPanel {
                corners,
                centroid: m.centroid,
                normal: m.normal,
                area: m.area,
                lambda,
                mu,
                carry,
            });
        }
    }
}
