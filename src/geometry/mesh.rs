//! 3D surface panel mesh assembly for wings and fuselages.
//!
//! Reconstructs:
//! - `panel_record_build_driver` (native `0x42b357`) — wing strip generation,
//! - `emit_grid_interpolate` (`0x440def`) — spanwise linear re-interpolation,
//! - `smooth_row_records` (`0x4352b7`) — wing seam averaging,
//! - `geometry_input_assembly_driver` (`0x432360`) — fuselage quad generation,
//! - `connectivity_table_repack` (`0x441cfc`) — `Z = 0` symmetry mirroring,
//! - `strip_interpolation_finalize` (`0x43f58f`) — planform `Sk` / `Lk` calculation.

use crate::constants::EPS_GEOM;
use crate::geometry::airfoil::twist_airfoil;
use crate::geometry::jet_mesh::{
    build_jet_streamtube, commit_nacelle_element, recompute_jet_panels,
};
use crate::geometry::junction::{
    apply_wing_fuselage_junction, apply_wing_wing_junction, decimate_and_resample_curve,
    FuselageRing, WingSection3D,
};
use crate::geometry::normals::{quad_metrics, recompute_all_normals};
use crate::geometry::spline::{cosine_spacing, fractional_cosine_spacing, resample_airfoil_contour};
use crate::geometry::transform::{apply_rigid_transform, rotate_point_rad, scale_point};
use crate::geometry::wake::build_wake_network;
use crate::model::{
    AircraftMesh, AirfoilProfile, ElementSpec, FuselageElement, JetStreamtubeMesh, NacelleElement,
    Panel, PansymInput, Strip, StripKind, Vec3, WingElement,
};

/// Assemble the complete 3D aircraft panel mesh from a parsed `.in` specification
/// (following the exact post-card sequence of `input_card_dispatch_driver`,
/// native `0x4273d1..0x427580`).
pub fn build_aircraft_mesh(input: &PansymInput) -> AircraftMesh {
    let mut panels: Vec<Panel> = Vec::new();
    let mut strips: Vec<Strip> = Vec::new();
    let mut ref_dims = input.ref_dims.clone();

    // Intermediate 3D geometry per element (after scale IM & rigid transform IP,
    // before wing-fuselage ICO intersection and spanwise re-interpolation)
    enum StagedElement<'a> {
        Wing {
            spec: &'a WingElement,
            nc: usize,
            raw_strips: Vec<Vec<[Vec3; 4]>>,
            sec_le: Vec<Vec3>,
            has_fuselage_junction: bool,
        },
        Fuselage {
            spec: &'a FuselageElement,
            base_rings: Vec<Vec<Vec3>>,
            rings: Vec<FuselageRing>,
        },
        Nacelle {
            spec: &'a NacelleElement,
        },
    }

    let mut staged: Vec<StagedElement<'_>> = Vec::with_capacity(input.elements.len());
    let mut jets: Vec<JetStreamtubeMesh> = Vec::new();
    for elem in &input.elements {
        match elem {
            ElementSpec::Wing(w) => {
                let (nc, raw_strips, sec_le) = stage_wing_element(w, &input.airfoils);
                staged.push(StagedElement::Wing {
                    spec: w,
                    nc,
                    raw_strips,
                    sec_le,
                    has_fuselage_junction: false,
                });
            }
            ElementSpec::Fuselage(f) => {
                let (base_rings, rings) = stage_fuselage_element(f);
                staged.push(StagedElement::Fuselage {
                    spec: f,
                    base_rings,
                    rings,
                });
            }
            ElementSpec::Nacelle(n) => {
                staged.push(StagedElement::Nacelle { spec: n });
            }
            ElementSpec::Jet(j) => {
                jets.push(build_jet_streamtube(j, input.config.symmetry));
            }
        }
    }

    // Resolve 3D wing-fuselage (`0x43b8a1`) and wing-wing (`0x435e68`) ICO intersections
    let mut junction_pairs: Vec<(usize, usize)> = Vec::new();
    let mut wing_wing_pairs: Vec<(usize, usize)> = Vec::new();
    for (i, el) in staged.iter().enumerate() {
        match el {
            StagedElement::Fuselage { spec: f, .. } if f.ico > 0 => {
                for &target_id in f.ncoe.iter().take(f.ico.min(3) as usize) {
                    if target_id == 0 {
                        continue;
                    }
                    if let Some(w_idx) = staged.iter().position(|e| {
                        matches!(e, StagedElement::Wing { spec: w, .. } if w.id == target_id.abs())
                    }) {
                        junction_pairs.push((i, w_idx));
                    }
                }
            }
            StagedElement::Wing { spec: host_w, .. } if host_w.ico > 0 => {
                for &target_id in host_w.ncoe.iter().take(host_w.ico.min(3) as usize) {
                    if target_id == 0 || target_id.abs() == host_w.id {
                        continue;
                    }
                    if let Some(w_idx) = staged.iter().position(|e| {
                        matches!(e, StagedElement::Wing { spec: w, .. } if w.id == target_id.abs())
                    }) {
                        wing_wing_pairs.push((i, w_idx));
                    }
                }
            }
            _ => {}
        }
    }

    for (f_idx, w_idx) in junction_pairs {
        // Extract wing inboard/outboard 3D root curves from raw_strips[0]
        let wing_pair = match &staged[w_idx] {
            StagedElement::Wing {
                nc, raw_strips, ..
            } if !raw_strips.is_empty() && raw_strips[0].len() == 2 * *nc && *nc > 0 => {
                let st0 = &raw_strips[0];
                let mut u0 = Vec::with_capacity(nc + 1);
                let mut u1 = Vec::with_capacity(nc + 1);
                let mut l0 = Vec::with_capacity(nc + 1);
                let mut l1 = Vec::with_capacity(nc + 1);
                for m in 0..*nc {
                    u0.push(st0[m][0]);
                    u1.push(st0[m][1]);
                    l0.push(st0[*nc + m][0]);
                    l1.push(st0[*nc + m][1]);
                }
                u0.push(st0[*nc - 1][2]);
                u1.push(st0[*nc - 1][3]);
                l0.push(st0[2 * *nc - 1][2]);
                l1.push(st0[2 * *nc - 1][3]);
                Some([
                    WingSection3D {
                        upper: u0,
                        lower: l0,
                    },
                    WingSection3D {
                        upper: u1,
                        lower: l1,
                    },
                ])
            }
            _ => None,
        };

        if let Some(mut secs) = wing_pair {
            let intersected = if let StagedElement::Fuselage {
                base_rings, rings, ..
            } = &mut staged[f_idx]
            {
                apply_wing_fuselage_junction(base_rings, rings, &mut secs)
            } else {
                false
            };
            // Write the intersected 3D root curve back into wing raw_strips[0] and sec_le[0]
            if intersected {
                if let StagedElement::Wing {
                    nc,
                    raw_strips,
                    sec_le,
                    has_fuselage_junction,
                    ..
                } = &mut staged[w_idx]
                {
                    let st0 = &mut raw_strips[0];
                    for m in 0..*nc {
                        st0[m][0] = secs[0].upper[m];
                        st0[m][2] = secs[0].upper[m + 1];
                        st0[*nc + m][0] = secs[0].lower[m];
                        st0[*nc + m][2] = secs[0].lower[m + 1];
                    }
                    if !sec_le.is_empty() {
                        sec_le[0] = secs[0].upper[0];
                    }
                    *has_fuselage_junction = true;
                }
            }
        }
    }

    // Resolve 3D wing-wing ICO intersections (`row_splice_kind2`, 0x435e68)
    for (host_idx, target_idx) in wing_wing_pairs {
        let host_quads: Vec<[Vec3; 4]> = match &staged[host_idx] {
            StagedElement::Wing { raw_strips, .. } => {
                raw_strips.iter().flat_map(|s| s.iter().copied()).collect()
            }
            _ => continue,
        };
        let target_pair = match &staged[target_idx] {
            StagedElement::Wing {
                nc, raw_strips, ..
            } if !raw_strips.is_empty() && raw_strips[0].len() == 2 * *nc && *nc > 0 => {
                let st0 = &raw_strips[0];
                let mut u0 = Vec::with_capacity(nc + 1);
                let mut u1 = Vec::with_capacity(nc + 1);
                let mut l0 = Vec::with_capacity(nc + 1);
                let mut l1 = Vec::with_capacity(nc + 1);
                for m in 0..*nc {
                    u0.push(st0[m][0]);
                    u1.push(st0[m][1]);
                    l0.push(st0[*nc + m][0]);
                    l1.push(st0[*nc + m][1]);
                }
                u0.push(st0[*nc - 1][2]);
                u1.push(st0[*nc - 1][3]);
                l0.push(st0[2 * *nc - 1][2]);
                l1.push(st0[2 * *nc - 1][3]);
                Some([
                    WingSection3D {
                        upper: u0,
                        lower: l0,
                    },
                    WingSection3D {
                        upper: u1,
                        lower: l1,
                    },
                ])
            }
            _ => None,
        };
        if let Some(mut secs) = target_pair {
            if apply_wing_wing_junction(&host_quads, &mut secs) {
                if let StagedElement::Wing {
                    nc,
                    raw_strips,
                    sec_le,
                    ..
                } = &mut staged[target_idx]
                {
                    let st0 = &mut raw_strips[0];
                    for m in 0..*nc {
                        st0[m][0] = secs[0].upper[m];
                        st0[m][2] = secs[0].upper[m + 1];
                        st0[*nc + m][0] = secs[0].lower[m];
                        st0[*nc + m][2] = secs[0].lower[m + 1];
                    }
                    if !sec_le.is_empty() {
                        sec_le[0] = secs[0].upper[0];
                    }
                }
            }
        }
    }

    // Commit staged elements in original input order
    let emit_tip_caps = input.config.nonlinear_wake != 0;
    for el in staged {
        match el {
            StagedElement::Wing {
                spec,
                nc,
                raw_strips,
                sec_le,
                has_fuselage_junction,
            } => commit_wing_element(
                spec,
                nc,
                raw_strips,
                sec_le,
                has_fuselage_junction,
                emit_tip_caps,
                &mut panels,
                &mut strips,
            ),
            StagedElement::Fuselage { spec, rings, .. } => {
                commit_fuselage_element(spec, &rings, &mut panels, &mut strips);
            }
            StagedElement::Nacelle { spec } => {
                commit_nacelle_element(spec, &mut panels, &mut strips);
            }
        }
    }

    // 1. Seam smoothing across adjacent strips of each wing (smooth_row_records, 0x4352b7)
    smooth_wing_seams(&mut panels, &strips);

    // 2. For wing strips with IME == 3, swap P0<->P1 and P2<->P3 so normals face outward (0x43a960)
    for strip in &mut strips {
        if strip.kind == StripKind::NonLifting && strip.kgss == 1 {
            strip.kgss = 3;
            for p in &mut panels[strip.panel_start..strip.panel_start + strip.panel_count] {
                p.corners.swap(0, 1);
                p.corners.swap(2, 3);
            }
        }
    }

    // 3. First normal pass (0x433ad2)
    recompute_all_normals(&mut panels, &strips);

    // 4. Z=0 symmetry mirroring when suM == 0 (connectivity_table_repack, 0x441cfc)
    let effective_symmetry = if input.config.symmetry < 0 {
        0
    } else if input.config.symmetry == 0 {
        mirror_mesh_across_z0(&mut panels, &mut strips);
        0
    } else {
        input.config.symmetry
    };

    // 5. Auto-compute reference area/span if chR > 0 (strip_interpolation_finalize, 0x43f58f)
    if input.config.ref_dims_mode > 0 {
        compute_planform_ref_dims(
            input.config.ref_dims_mode,
            effective_symmetry,
            &panels,
            &strips,
            &mut ref_dims,
        );
    }
    if ref_dims.ref_span == 0.0 || ref_dims.ref_span.is_nan() {
        ref_dims.ref_span = 1.0;
    }

    // 6. Optional global aircraft shift/rotation (prH != 0, native 0x43aa85)
    let mut angle_report_offset = Vec3::default();
    let mut wake_aux_vec = input.wake_aux_vec;
    if let Some(ref tf) = input.global_transform {
        for p in &mut panels {
            for c in &mut p.corners {
                *c = apply_rigid_transform(*c, tf);
            }
        }
        for st in &mut strips {
            if let Some(ref mut ct_quads) = st.carry_through_quads {
                for q in ct_quads {
                    for c in q {
                        *c = apply_rigid_transform(*c, tf);
                    }
                }
            }
        }
        // Native `0x43aa85:428-445`: transform moment reference (CG), wake_aux_vec, and
        // any `IT = 4` jet streamtubes; store (FIx, FIy, FIz) angle offsets for `.ou` reporting.
        ref_dims.cg = apply_rigid_transform(ref_dims.cg, tf);
        wake_aux_vec = apply_rigid_transform(wake_aux_vec, tf);
        for jet in &mut jets {
            for ring in &mut jet.nodes {
                for pt in ring {
                    *pt = apply_rigid_transform(*pt, tf);
                }
            }
            jet.origin = apply_rigid_transform(jet.origin, tf);
            recompute_jet_panels(jet);
        }
        angle_report_offset = tf.angles_deg;
    }

    // 7. Final normal pass and strip geometric summaries (area, chord, TE midpoint)
    recompute_all_normals(&mut panels, &strips);
    update_strip_summaries(&panels, &mut strips);

    // 8. Half-model area convention: when suM > 0, Sk = Sk * 0.5 (0x427545)
    if effective_symmetry > 0 {
        ref_dims.ref_area *= 0.5;
    }

    // 9. Build initial trailing wake strips and vortex filaments (0x427bc1).
    //    For linear fixed wake (neL == 0), wake inclination uses ANGPEL only
    //    so a single AIC matrix can be superposed across all (Alpha, Beta) regimes.
    let (wake_panels, wake_filaments, strip_wake_links, carry_through_wake_links) =
        build_wake_network(
            &panels,
            &strips,
            ref_dims.ref_chord,
            ref_dims.wake_step,
            ref_dims.wake_x_end,
            input.wake_angle_deg,
            0.0,
            input.config.nonlinear_wake != 0,
        );

    AircraftMesh {
        panels,
        strips,
        wake_panels,
        wake_filaments,
        strip_wake_links,
        carry_through_wake_links,
        ref_dims,
        symmetry: effective_symmetry,
        angle_report_offset,
        wake_aux_vec,
        jets,
    }
}

/// Stage a wing element in 3D global coordinates (after local scaling `IM` and
/// rigid transform `IP`, prior to wing-fuselage `ICO` intersection and spanwise
/// re-interpolation `II`; native `0x42b357`).
fn stage_wing_element(
    w: &WingElement,
    airfoils: &[AirfoilProfile],
) -> (usize, Vec<Vec<[Vec3; 4]>>, Vec<Vec3>) {
    if w.sections.len() < 2 {
        return (0, Vec::new(), Vec::new());
    }

    // Resolve chordwise x/c stations (0x42b7a6..0x42b9fb)
    let t_stations: Vec<f64> = if w.nu_raw < 0 {
        cosine_spacing((-w.nu_raw) as usize)
    } else if w.nu_raw > 100 {
        fractional_cosine_spacing(w.nu_raw)
    } else if w.nu_raw == 0 {
        let first_id = w.sections[0].airfoil_id.abs();
        let af = find_airfoil(airfoils, first_id);
        let mut xs: Vec<f64> = (0..=af.le_index).rev().map(|i| af.x[i]).collect();
        normalize_unit_interval(&mut xs);
        xs
    } else {
        let mut xs = w.chord_stations.clone();
        normalize_unit_interval(&mut xs);
        xs
    };

    let nu = t_stations.len();
    if nu < 2 {
        return (0, Vec::new(), Vec::new());
    }
    let nc = nu - 1; // panels per surface (upper or lower)
    let panels_per_strip = if w.ime == 2 { nc } else { 2 * nc };

    // Keep track of emitted strips as Vec<Vec<[Vec3; 4]>> before spanwise re-interpolation
    let ns = w.sections.len();
    let mut raw_strips: Vec<Vec<[Vec3; 4]>> = Vec::with_capacity(ns - 1);

    // Working copies of section LE/TE points (rotated in place during local dihedral rolls)
    let mut sec_le: Vec<Vec3> = w.sections.iter().map(|s| s.le).collect();
    let mut sec_te: Vec<Vec3> = w.sections.iter().map(|s| s.te).collect();

    for k in 0..ns - 1 {
        let s0 = &w.sections[k];
        let s1 = &w.sections[k + 1];

        let af0 = find_airfoil(airfoils, s0.airfoil_id.abs());
        let af1 = find_airfoil(airfoils, s1.airfoil_id.abs());

        let (tx0, ty0) = twist_airfoil(af0, s0.twist_deg);
        let (tx1, ty1) = twist_airfoil(af1, s1.twist_deg);
        let (rx0, ry0) = resample_airfoil_contour(&tx0, &ty0, &t_stations);
        let (rx1, ry1) = resample_airfoil_contour(&tx1, &ty1, &t_stations);

        // Local dihedral roll angle phi (0x42c2dc..0x42c48b)
        let dy = sec_le[k + 1].y - sec_le[k].y;
        let dz = sec_le[k + 1].z - sec_le[k].z;
        let mut phi = if k == 0 && dy.abs() < 1e-12 {
            0.0
        } else {
            -dy.atan2(dz)
        };
        if s0.airfoil_id < 0 || s1.airfoil_id < 0 {
            phi = 0.0;
        }

        let piv = sec_le[k];
        if phi.abs() >= EPS_GEOM {
            for p in &mut sec_le {
                *p = rotate_point_rad(*p, Vec3::default(), piv, phi, 0.0, 0.0);
            }
            for p in &mut sec_te {
                *p = rotate_point_rad(*p, Vec3::default(), piv, phi, 0.0, 0.0);
            }
            for st in &mut raw_strips {
                for quad in st {
                    for c in quad {
                        *c = rotate_point_rad(*c, Vec3::default(), piv, phi, 0.0, 0.0);
                    }
                }
            }
        }

        let ch0 = if w.ib.abs() == 1 {
            ((sec_le[k].x - sec_te[k].x).powi(2) + (sec_le[k].z - sec_te[k].z).powi(2)).sqrt()
        } else {
            s0.chord
        };
        let ch1 = if w.ib.abs() == 1 {
            ((sec_le[k + 1].x - sec_te[k + 1].x).powi(2)
                + (sec_le[k + 1].z - sec_te[k + 1].z).powi(2))
            .sqrt()
        } else {
            s1.chord
        };

        let (sk0, ck0) = if ch0 >= EPS_GEOM {
            let s = ((sec_te[k].z - sec_le[k].z) / ch0).clamp(-1.0, 1.0);
            (s, (1.0 - s * s).max(0.0).sqrt())
        } else {
            (0.0, 0.0)
        };
        let (sk1, ck1) = if ch1 >= EPS_GEOM {
            let s = ((sec_te[k + 1].z - sec_le[k + 1].z) / ch1).clamp(-1.0, 1.0);
            (s, (1.0 - s * s).max(0.0).sqrt())
        } else {
            (0.0, 0.0)
        };

        let n_pts = 2 * nu - 1;
        let mut pts0 = Vec::with_capacity(n_pts);
        let mut pts1 = Vec::with_capacity(n_pts);
        for j in 0..n_pts {
            pts0.push(Vec3::new(
                rx0[j] * ch0 * ck0 + sec_le[k].x,
                ry0[j] * ch0 + sec_le[k].y,
                rx0[j] * ch1 * sk0 + sec_le[k].z,
            ));
            pts1.push(Vec3::new(
                rx1[j] * ch1 * ck1 + sec_le[k + 1].x,
                ry1[j] * ch1 + sec_le[k + 1].y,
                rx1[j] * ch1 * sk1 + sec_le[k + 1].z,
            ));
        }

        // Emit panels for this raw strip: upper (LE->TE) then lower (LE->TE) (0x42ca23)
        let le = nu - 1;
        let mut strip_quads = Vec::with_capacity(panels_per_strip);
        if w.ime == 2 {
            // Thin camber surface: average upper & lower Y (0x42d036)
            for m in 0..nc {
                let su = le + m;
                let sl = le - m;
                let avg = |a: Vec3, b: Vec3| Vec3::new(a.x, 0.5 * (a.y + b.y), a.z);
                strip_quads.push([
                    avg(pts0[su], pts0[sl]),
                    avg(pts1[su], pts1[sl]),
                    avg(pts0[su + 1], pts0[sl - 1]),
                    avg(pts1[su + 1], pts1[sl - 1]),
                ]);
            }
        } else {
            // Upper surface: m = 0..nc-1 (LE -> TE)
            for m in 0..nc {
                let s = le + m;
                strip_quads.push([pts0[s], pts1[s], pts0[s + 1], pts1[s + 1]]);
            }
            // Lower surface: m = 0..nc-1 (LE -> TE)
            for m in 0..nc {
                let s = le - m;
                strip_quads.push([pts0[s], pts1[s], pts0[s - 1], pts1[s - 1]]);
            }
        }
        raw_strips.push(strip_quads);

        // Un-roll by -phi (0x42d0fe)
        if phi.abs() >= EPS_GEOM {
            for p in &mut sec_le {
                *p = rotate_point_rad(*p, Vec3::default(), piv, -phi, 0.0, 0.0);
            }
            for p in &mut sec_te {
                *p = rotate_point_rad(*p, Vec3::default(), piv, -phi, 0.0, 0.0);
            }
            for st in &mut raw_strips {
                for quad in st {
                    for c in quad {
                        *c = rotate_point_rad(*c, Vec3::default(), piv, -phi, 0.0, 0.0);
                    }
                }
            }
        }
    }

    // Optional element scaling IM (0x433c84)
    if let Some(sc) = w.scale {
        for st in &mut raw_strips {
            for quad in st {
                for c in quad {
                    *c = scale_point(*c, sc);
                }
            }
        }
        for p in &mut sec_le {
            *p = scale_point(*p, sc);
        }
    }

    // Optional element rigid transform IP (0x433e96)
    if let Some(ref tf) = w.transform {
        for st in &mut raw_strips {
            for quad in st {
                for c in quad {
                    *c = apply_rigid_transform(*c, tf);
                }
            }
        }
        for p in &mut sec_le {
            *p = apply_rigid_transform(*p, tf);
        }
    }

    (nc, raw_strips, sec_le)
}

/// Apply optional spanwise re-interpolation `II` and commit wing strips & panels
/// into the global aircraft mesh (`0x440def`, `0x42d921..0x42db61`).
#[allow(clippy::too_many_arguments)]
fn commit_wing_element(
    w: &WingElement,
    nc: usize,
    raw_strips: Vec<Vec<[Vec3; 4]>>,
    sec_le: Vec<Vec3>,
    has_fuselage_junction: bool,
    emit_tip_caps: bool,
    out_panels: &mut Vec<Panel>,
    out_strips: &mut Vec<Strip>,
) {
    if raw_strips.is_empty() || nc == 0 {
        return;
    }

    // Optional spanwise re-interpolation II (emit_grid_interpolate, 0x440def)
    let final_strips = if let Some(ref fracs) = w.span_fractions {
        interpolate_wing_spanwise(&raw_strips, &sec_le, fracs)
    } else {
        raw_strips
    };

    // Commit strips & panels to global mesh (0x42d921..0x42db61)
    let strip_kind = match w.ime {
        2 => StripKind::LiftingThin,
        3 => StripKind::NonLifting,
        _ => StripKind::LiftingClosed,
    };

    let n_final = final_strips.len();
    let first_strip_quads = final_strips.first().cloned();
    let last_strip_quads = final_strips.last().cloned();

    for (local_strip_idx, st_quads) in final_strips.into_iter().enumerate() {
        let strip_idx = out_strips.len();
        let panel_start = out_panels.len();

        let emitted: &[[Vec3; 4]] = if w.ime == 3 && st_quads.len() == 2 * nc {
            // IME == 3 emits lower-surface half only with NL = 0 (0x42d921)
            &st_quads[nc..]
        } else {
            &st_quads[..]
        };

        // When coupled to a fuselage (ICO > 0), record the horizontal wing-body
        // carry-through virtual strip extruded from the fuselage junction curve
        // inward to Z = 0 (`PANEL_TABLE` @ 0x1DC3C18, native 0x43e3a6..0x43e426).
        let carry_through_quads =
            if has_fuselage_junction && local_strip_idx == 0 && strip_kind != StripKind::NonLifting
            {
                let ct: Vec<[Vec3; 4]> = emitted
                    .iter()
                    .map(|q| {
                        [
                            Vec3::new(q[0].x, q[0].y, 0.0),
                            q[0],
                            Vec3::new(q[2].x, q[2].y, 0.0),
                            q[2],
                        ]
                    })
                    .collect();
                Some(ct)
            } else {
                None
            };

        for (local_idx, &corners) in emitted.iter().enumerate() {
            out_panels.push(Panel {
                corners,
                centroid: Vec3::default(),
                normal: Vec3::new(0.0, 1.0, 0.0),
                area: 0.0,
                chord_len: 0.0,
                span_len: 0.0,
                strip_idx,
                local_idx,
                is_lower_surface: false,
            });
        }

        out_strips.push(Strip {
            id: strip_idx + 1,
            element_id: w.id,
            kind: strip_kind,
            kgss: 1,
            wake_panel_count: if w.ime == 3 { 0 } else { w.wake_panels },
            panel_start,
            panel_count: emitted.len(),
            strip_area: 0.0,
            chord: 0.0,
            te_mid: Vec3::default(),
            le_mid: Vec3::default(),
            nbl_ref_pt: Vec3::default(),
            local_moment_origin: Vec3::default(),
            span_width: 0.0,
            is_mirrored: false,
            fin: w.fin,
            ibo: w.ibo,
            carry_through_quads,
        });
    }

    // Native `0x42b357:1646-1780`: when `neL != 0 && IME == 1 && IBO != 0`, emit
    // non-lifting root/tip cap strips closing the airfoil thickness at free side edges.
    if emit_tip_caps && strip_kind == StripKind::LiftingClosed && w.ibo != 0 && n_final > 0 {
        if (w.ibo == 1 || w.ibo == 3) && first_strip_quads.as_ref().is_some_and(|q| q.len() == 2 * nc)
        {
            let fq = first_strip_quads.as_ref().expect("checked");
            emit_wing_cap_strip(w, fq, nc, false, out_panels, out_strips);
        }
        if (w.ibo == 2 || w.ibo == 3) && last_strip_quads.as_ref().is_some_and(|q| q.len() == 2 * nc)
        {
            let lq = last_strip_quads.as_ref().expect("checked");
            emit_wing_cap_strip(w, lq, nc, true, out_panels, out_strips);
        }
    }
}

/// Emit a non-lifting airfoil end-cap strip (`IME = 3, KGSS = 3`) closing the
/// upper and lower edges at the inboard (`is_tip == false`) or outboard (`is_tip == true`)
/// side of a closed lifting wing (`0x42b357:1646`).
fn emit_wing_cap_strip(
    w: &WingElement,
    strip_quads: &[[Vec3; 4]],
    nc: usize,
    is_tip: bool,
    out_panels: &mut Vec<Panel>,
    out_strips: &mut Vec<Strip>,
) {
    let strip_idx = out_strips.len();
    let panel_start = out_panels.len();
    let (front_idx, rear_idx) = if is_tip { (1, 3) } else { (0, 2) };
    for m in 0..nc {
        let u_f = strip_quads[m][front_idx];
        let u_r = strip_quads[m][rear_idx];
        let l_f = strip_quads[nc + m][front_idx];
        let l_r = strip_quads[nc + m][rear_idx];
        // Outward normal: +Z at outboard tip, -Z at inboard root
        let corners = if is_tip {
            [u_f, l_f, u_r, l_r]
        } else {
            [l_f, u_f, l_r, u_r]
        };
        out_panels.push(Panel {
            corners,
            centroid: Vec3::default(),
            normal: Vec3::new(0.0, 0.0, if is_tip { 1.0 } else { -1.0 }),
            area: 0.0,
            chord_len: 0.0,
            span_len: 0.0,
            strip_idx,
            local_idx: m,
            is_lower_surface: false,
        });
    }
    out_strips.push(Strip {
        id: strip_idx + 1,
        element_id: w.id,
        kind: StripKind::NonLifting,
        kgss: 3,
        wake_panel_count: 0,
        panel_start,
        panel_count: nc,
        strip_area: 0.0,
        chord: 0.0,
        te_mid: Vec3::default(),
        le_mid: Vec3::default(),
        nbl_ref_pt: Vec3::default(),
        local_moment_origin: Vec3::default(),
        span_width: 0.0,
        is_mirrored: false,
        fin: w.fin,
        ibo: 0,
        carry_through_quads: None,
    });
}

/// Spanwise linear re-interpolation across wing strips (`emit_grid_interpolate`,
/// native `0x440def`).
fn interpolate_wing_spanwise(
    raw_strips: &[Vec<[Vec3; 4]>],
    sec_le: &[Vec3],
    z_fracs: &[f64],
) -> Vec<Vec<[Vec3; 4]>> {
    if raw_strips.is_empty() || z_fracs.len() < 2 {
        return raw_strips.to_vec();
    }
    let mut work = raw_strips.to_vec();
    let n_raw = work.len();
    let n_chord = work[0].len();

    // Average shared spanwise seam corners when >1 raw strip (strip_even_field_box_smooth, 0x44360d)
    for s in 0..n_raw.saturating_sub(1) {
        let (left, right) = work.split_at_mut(s + 1);
        for (lc, rc) in left[s].iter_mut().zip(right[0].iter_mut()).take(n_chord) {
            let p_front = lc[1].add(rc[0]).scale(0.5);
            let p_rear = lc[3].add(rc[2]).scale(0.5);
            lc[1] = p_front;
            rc[0] = p_front;
            lc[3] = p_rear;
            rc[2] = p_rear;
        }
    }

    // Rotate wing into Z-aligned plane by overall roll psi (0x440e22)
    let p_root = sec_le[0];
    let p_tip = sec_le[sec_le.len() - 1];
    let psi = (p_tip.y - p_root.y).atan2(p_tip.z - p_root.z);
    if psi.abs() >= EPS_GEOM {
        for st in &mut work {
            for quad in st {
                for pt in quad {
                    *pt = rotate_point_rad(*pt, Vec3::default(), p_root, -psi, 0.0, 0.0);
                }
            }
        }
    }

    let ni = z_fracs.len();
    let mut out = vec![vec![[Vec3::default(); 4]; n_chord]; ni - 1];

    // Interpolate front and rear edges linearly in Z for each chordwise row c
    for c in 0..n_chord {
        // Collect (n_raw + 1) spanwise polyline points along the front and rear edges
        let mut front_pts = Vec::with_capacity(n_raw + 1);
        let mut rear_pts = Vec::with_capacity(n_raw + 1);
        front_pts.push(work[0][c][0]);
        rear_pts.push(work[0][c][2]);
        for st in &work {
            front_pts.push(st[c][1]);
            rear_pts.push(st[c][3]);
        }

        let z_f0 = front_pts[0].z;
        let z_f1 = front_pts[n_raw].z;
        let z_r0 = rear_pts[0].z;
        let z_r1 = rear_pts[n_raw].z;

        let new_front: Vec<Vec3> = z_fracs
            .iter()
            .map(|&f| interp_polyline_by_z(&front_pts, z_f0 + (z_f1 - z_f0) * f))
            .collect();
        let new_rear: Vec<Vec3> = z_fracs
            .iter()
            .map(|&f| interp_polyline_by_z(&rear_pts, z_r0 + (z_r1 - z_r0) * f))
            .collect();

        for i in 0..ni - 1 {
            out[i][c] = [
                new_front[i],
                new_front[i + 1],
                new_rear[i],
                new_rear[i + 1],
            ];
        }
    }

    // Rotate back by +psi
    if psi.abs() >= EPS_GEOM {
        for st in &mut out {
            for quad in st {
                for pt in quad {
                    *pt = rotate_point_rad(*pt, Vec3::default(), p_root, psi, 0.0, 0.0);
                }
            }
        }
    }

    out
}

/// Linearly interpolate `(x, y, z)` along a monotonic-in-`z` polyline at target `zq`
/// (`guarded_linear_interpolate`, native `0x4346ae`).
fn interp_polyline_by_z(pts: &[Vec3], zq: f64) -> Vec3 {
    let n = pts.len();
    if n == 0 {
        return Vec3::default();
    }
    if n == 1 {
        return pts[0];
    }
    let ascending = pts[n - 1].z >= pts[0].z;
    for k in 0..n - 1 {
        let a = pts[k];
        let b = pts[k + 1];
        let in_seg = if ascending {
            zq >= a.z - EPS_GEOM && zq <= b.z + EPS_GEOM
        } else {
            zq <= a.z + EPS_GEOM && zq >= b.z - EPS_GEOM
        };
        if in_seg || k == n - 2 {
            let dz = b.z - a.z;
            let t = if dz.abs() > EPS_GEOM {
                ((zq - a.z) / dz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Vec3::new(
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
            );
        }
    }
    pts[n - 1]
}

/// Stage a fuselage element's 3D cross-section rings (after axial re-slicing,
/// circumferential arc-length resampling, scaling `IM`, and rigid transform `IP`;
/// native `0x432360`).
///
/// Returns `(base_rings, rings)` where `base_rings` are the continuous unsplit
/// 3D rings used for ray-intersection queries and `rings` are initially `Closed`
/// rings that may subsequently be split around wing-root cutouts (`ICO != 0`).
fn stage_fuselage_element(f: &FuselageElement) -> (Vec<Vec<Vec3>>, Vec<FuselageRing>) {
    if f.sections.len() < 2 {
        return (Vec::new(), Vec::new());
    }

    // Optional axial re-slicing (II != 0 && NI != 0, native 0x4342c8)
    let mut secs = f.sections.clone();
    if let Some((ni_raw, ref stations)) = f.axial_stations {
        let nu = secs[0].len();
        let x0 = secs[0][0].x;
        let x1 = secs[secs.len() - 1][0].x;
        let target_xs: Vec<f64> = if ni_raw < 0 {
            stations.iter().map(|&fr| x0 + (x1 - x0) * fr).collect()
        } else {
            stations.clone()
        };
        let mut resliced = Vec::with_capacity(target_xs.len());
        for &xq in &target_xs {
            let mut ring = Vec::with_capacity(nu);
            for j in 0..nu {
                let line: Vec<Vec3> = secs.iter().map(|s| s[j]).collect();
                ring.push(interp_polyline_by_x(&line, xq));
            }
            resliced.push(ring);
        }
        secs = resliced;
    }

    // Optional circumferential equal-arc-length resampling (UI != 0 && NL >= 2, native 0x434cc3)
    if let Some((ui, nl)) = f.circ_resample {
        if ui != 0 && nl >= 2 {
            secs = secs
                .into_iter()
                .map(|ring| resample_polyline_arc_length(&ring, nl))
                .collect();
        }
    }

    // Optional element scaling & rigid transform
    if let Some(sc) = f.scale {
        for ring in &mut secs {
            for p in ring {
                *p = scale_point(*p, sc);
            }
        }
    }
    if let Some(ref tf) = f.transform {
        for ring in &mut secs {
            for p in ring {
                *p = apply_rigid_transform(*p, tf);
            }
        }
    }

    let rings = secs.iter().cloned().map(FuselageRing::Closed).collect();
    (secs, rings)
}

/// Commit staged fuselage rings (including any open-window `Split` junction rings)
/// into quadrilateral panels and strips (`IT = 1`, native `0x432360`).
fn commit_fuselage_element(
    f: &FuselageElement,
    rings: &[FuselageRing],
    out_panels: &mut Vec<Panel>,
    out_strips: &mut Vec<Strip>,
) {
    if rings.len() < 2 {
        return;
    }
    let n_circ = rings[0].panel_count();
    if n_circ == 0 {
        return;
    }

    // Emit one strip per axial bay s in 0..rings.len()-1, each with n_circ circumferential panels.
    // Fuselage rings march bottom -> side (+Z) -> top, so ordering (P0,P1,P2,P3) =
    // (top-front, bottom-front, top-rear, bottom-rear) yields d1=+X, d2=+Y and
    // outward normal d1 x d2 = +Z (consistent with quad_metrics and reduced_quadrilateral_influence).
    for s in 0..rings.len() - 1 {
        let strip_idx = out_strips.len();
        let panel_start = out_panels.len();
        for j in 0..n_circ {
            let (f_lo, f_hi) = rings[s].panel_edge(j);
            let (r_lo, r_hi) = rings[s + 1].panel_edge(j);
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
            element_id: f.id,
            kind: StripKind::NonLifting,
            kgss: 3,
            wake_panel_count: 0,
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
            fin: f.fin,
            ibo: 0,
            carry_through_quads: None,
        });
    }
}

/// Resample a 3D fuselage cross-section ring to `target_n` points spaced uniformly
/// by cumulative arc length with near-duplicate decimation (`decimate_and_resample_curve`,
/// native `0x42acaa`, `0x434cc3`).
fn resample_polyline_arc_length(pts: &[Vec3], target_n: usize) -> Vec<Vec3> {
    decimate_and_resample_curve(pts, target_n)
}

fn interp_polyline_by_x(pts: &[Vec3], xq: f64) -> Vec3 {
    let n = pts.len();
    if n == 0 {
        return Vec3::default();
    }
    if n == 1 {
        return pts[0];
    }
    for k in 0..n - 1 {
        let a = pts[k];
        let b = pts[k + 1];
        if (xq >= a.x - EPS_GEOM && xq <= b.x + EPS_GEOM) || k == n - 2 {
            let dx = b.x - a.x;
            let t = if dx.abs() > EPS_GEOM {
                ((xq - a.x) / dx).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Vec3::new(
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
            );
        }
    }
    pts[n - 1]
}

/// Average shared spanwise seam vertices between consecutive strips of the same
/// wing element (`smooth_row_records`, native `0x4352b7`).
fn smooth_wing_seams(panels: &mut [Panel], strips: &[Strip]) {
    for i in 0..strips.len().saturating_sub(1) {
        let a = &strips[i];
        let b = &strips[i + 1];
        if a.element_id != b.element_id
            || a.kind == StripKind::NonLifting
            || a.panel_count != b.panel_count
        {
            continue;
        }
        for c in 0..a.panel_count {
            let ia = a.panel_start + c;
            let ib = b.panel_start + c;
            let f_mid = panels[ia].corners[1].add(panels[ib].corners[0]).scale(0.5);
            let r_mid = panels[ia].corners[3].add(panels[ib].corners[2]).scale(0.5);
            panels[ia].corners[1] = f_mid;
            panels[ib].corners[0] = f_mid;
            panels[ia].corners[3] = r_mid;
            panels[ib].corners[2] = r_mid;
        }
    }
}

/// Mirror all non-fin strips across `Z = 0` when `suM == 0`
/// (`connectivity_table_repack`, native `0x441cfc`).
///
/// Negates `Z`, swaps inboard/outboard corners (`P0 <-> P1`, `P2 <-> P3`) so
/// outward panel normal orientation is preserved, reverses strip order within
/// each mirrored lifting element, and swaps `IBO` left/right flags `1 <-> 2`
/// (`0x441cfc:449-518`).
fn mirror_mesh_across_z0(panels: &mut Vec<Panel>, strips: &mut Vec<Strip>) {
    let orig_strips = strips.clone();
    // Group contiguous original strips by (element_id, kind) so lifting elements
    // can be emitted in reversed spanwise order (tip -> root) on the mirrored side.
    let mut idx = 0usize;
    while idx < orig_strips.len() {
        let elem_id = orig_strips[idx].element_id;
        let kind = orig_strips[idx].kind;
        let mut end = idx + 1;
        while end < orig_strips.len()
            && orig_strips[end].element_id == elem_id
            && orig_strips[end].kind == kind
        {
            end += 1;
        }
        let group = &orig_strips[idx..end];
        let reverse_order = kind != StripKind::NonLifting;
        let order: Vec<usize> = if reverse_order {
            (0..group.len()).rev().collect()
        } else {
            (0..group.len()).collect()
        };

        for local_g in order {
            let st = &group[local_g];
            if st.fin >= 1 {
                continue;
            }
            let new_strip_idx = strips.len();
            let new_start = panels.len();
            for local in 0..st.panel_count {
                let src = panels[st.panel_start + local];
                let mir = |p: Vec3| Vec3::new(p.x, p.y, -p.z);
                let corners = [
                    mir(src.corners[1]),
                    mir(src.corners[0]),
                    mir(src.corners[3]),
                    mir(src.corners[2]),
                ];
                panels.push(Panel {
                    corners,
                    centroid: Vec3::default(),
                    normal: Vec3::new(0.0, 1.0, 0.0),
                    area: 0.0,
                    chord_len: 0.0,
                    span_len: 0.0,
                    strip_idx: new_strip_idx,
                    local_idx: local,
                    is_lower_surface: src.is_lower_surface,
                });
            }
            let mut cloned = st.clone();
            cloned.id = new_strip_idx + 1;
            cloned.panel_start = new_start;
            cloned.is_mirrored = true;
            // Swap left/right side-edge wake shedding flags `1 <-> 2` on mirror side
            cloned.ibo = match st.ibo {
                1 => 2,
                2 => 1,
                other => other,
            };
            // Mirror any wing-body carry-through strip across Z = 0 (`_BFLY_D1`, 0x442b60)
            if let Some(ref mut ct_quads) = cloned.carry_through_quads {
                let mir = |p: Vec3| Vec3::new(p.x, p.y, -p.z);
                for q in ct_quads.iter_mut() {
                    *q = [mir(q[1]), mir(q[0]), mir(q[3]), mir(q[2])];
                }
            }
            strips.push(cloned);
        }
        idx = end;
    }
}

/// Auto-compute reference area `Sk` and span from planform projection of
/// element `NE = chR` (`strip_interpolation_finalize`, native `0x43f58f`).
///
/// Runs before `suM == 0` mirroring, so half-model inputs (`symmetry >= 0`) are
/// doubled to full-aircraft `Sk` and `Lk` (with root carry-through extrapolation
/// to `Z = 0` if the inboard edge sits on a fuselage wall).
fn compute_planform_ref_dims(
    ref_elem_id: i32,
    symmetry: i32,
    panels: &[Panel],
    strips: &[Strip],
    ref_dims: &mut crate::model::RefDims,
) {
    let mut planform_area = 0.0_f64;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut elem_strips: Vec<&Strip> = Vec::new();
    for st in strips {
        if st.element_id != ref_elem_id || st.kind == StripKind::NonLifting {
            continue;
        }
        elem_strips.push(st);
        let half = if st.kind == StripKind::LiftingClosed {
            st.panel_count / 2
        } else {
            st.panel_count
        };
        for p in &panels[st.panel_start..st.panel_start + half] {
            let flat = [
                Vec3::new(p.corners[0].x, 0.0, p.corners[0].z),
                Vec3::new(p.corners[1].x, 0.0, p.corners[1].z),
                Vec3::new(p.corners[2].x, 0.0, p.corners[2].z),
                Vec3::new(p.corners[3].x, 0.0, p.corners[3].z),
            ];
            planform_area += quad_metrics(&flat).area;
            for c in &p.corners {
                z_min = z_min.min(c.z);
                z_max = z_max.max(c.z);
            }
        }
    }

    // Native `0x43f58f`: if a half-model wing root was clipped by a fuselage (`z_min > 0`),
    // include the carry-through planform area projected to `Z = 0`.
    if symmetry > 0 && z_min > EPS_GEOM {
        if let Some(st0) = elem_strips.first() {
            if let Some(ref ct) = st0.carry_through_quads {
                let half = if st0.kind == StripKind::LiftingClosed {
                    ct.len() / 2
                } else {
                    ct.len()
                };
                for q in &ct[..half] {
                    let flat = [
                        Vec3::new(q[0].x, 0.0, q[0].z),
                        Vec3::new(q[1].x, 0.0, q[1].z),
                        Vec3::new(q[2].x, 0.0, q[2].z),
                        Vec3::new(q[3].x, 0.0, q[3].z),
                    ];
                    planform_area += quad_metrics(&flat).area;
                }
                z_min = 0.0;
            }
        }
    }

    if planform_area > EPS_GEOM {
        // Native `0x43f58f:410-419`: `summary_total` (`Sk`) stores `total_norm * 0.5`
        // directly (half-wing planform when `suM > 0`, full planform when `suM <= 0`),
        // while `Lk` doubles `(z_max - z_min)` when `suM > 0`.
        ref_dims.ref_area = planform_area;
        if z_max > z_min {
            ref_dims.ref_span = if symmetry > 0 {
                2.0 * (z_max - z_min)
            } else {
                z_max - z_min
            };
        }
    }
}

/// Populate per-strip planform `strip_area`, local `chord`, `te_mid`, and `span_width`
/// matching `IBLOCK AREA` and `NBL CHORD/XB/YB/ZB` in `.ou` (`0x422c32`).
fn update_strip_summaries(panels: &[Panel], strips: &mut [Strip]) {
    for st in strips.iter_mut() {
        if st.panel_count == 0 {
            continue;
        }
        let slice = &panels[st.panel_start..st.panel_start + st.panel_count];
        if st.kind == StripKind::NonLifting {
            let first = &slice[0];
            let last = &slice[slice.len() - 1];
            let dx = (first.corners[2].x - first.corners[0].x).abs();
            // Native IBLOCK AREA for KGSS=3 fuselage bays reports the axial bay length dx
            st.strip_area = dx;
            st.chord = dx.max(EPS_GEOM);
            st.te_mid = first.centroid;
            st.le_mid = first.centroid;
            // Native 0x423ddc (`KGSS != 1`): NBL Table 2 (XB, YB, ZB) reports the closing panel midpoint
            st.nbl_ref_pt = last.centroid;
            st.local_moment_origin = first.centroid;
            st.span_width = (first.corners[1].z - first.corners[0].z).abs();
        } else {
            let nc = if st.kind == StripKind::LiftingClosed {
                st.panel_count / 2
            } else {
                st.panel_count
            };
            let le_p = &slice[0];
            let te_p = &slice[nc - 1];
            let le_mid = le_p.corners[0].add(le_p.corners[1]).scale(0.5);
            let te_mid = te_p.corners[2].add(te_p.corners[3]).scale(0.5);
            let chord_vec = te_mid.sub(le_mid);
            let span_vec = te_p.corners[3].sub(te_p.corners[2]);
            let chord = chord_vec.norm();
            let strip_area = chord_vec.cross(span_vec).norm();
            st.chord = chord;
            st.strip_area = strip_area;
            st.te_mid = te_mid;
            st.le_mid = le_mid;
            // Native 0x423c20 (`KGSS == 1`): NBL Table 2 (XB, YB, ZB) is the TE midpoint;
            // local strip moments are accumulated around the strip LE midpoint.
            st.nbl_ref_pt = te_mid;
            st.local_moment_origin = le_mid;
            st.span_width = span_vec.norm();
        }
    }
}

fn find_airfoil(airfoils: &[AirfoilProfile], id: i32) -> &AirfoilProfile {
    airfoils
        .iter()
        .find(|a| a.id == id)
        .or_else(|| airfoils.first())
        .expect("airfoil table is empty")
}

fn normalize_unit_interval(xs: &mut [f64]) {
    if xs.len() < 2 {
        return;
    }
    let t0 = xs[0];
    let span = xs[xs.len() - 1] - t0;
    if span.abs() > 1e-12 {
        for v in xs.iter_mut() {
            *v = (*v - t0) / span;
        }
    }
}
