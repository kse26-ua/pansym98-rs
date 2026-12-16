//! AutoCAD DXF `3DFACE` geometry exporter.
//!
//! Reconstructs `write_dxf_header` (native `FUN_00401000`, `0x401000..0x4014c7`)
//! and `write_dxf_geometry_file` (native `FUN_004014c7`, `0x4014c7..0x4018c8`).
//!
//! Every surface quadrilateral panel `(P0, P1, P2, P3)` is emitted as an AutoCAD
//! `3DFACE` entity in cyclic vertex order `(P0, P1, P3, P2)` with coordinates
//! converted from meters to millimeters (`* 1000.0`). Optional wake panels can
//! also be emitted on a separate `WAKE` layer.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::model::{AircraftMesh, Vec3};

/// Scale factor from meters (internal solver units) to millimeters (DXF output, `0x4015a0`).
const METERS_TO_MM: f64 = 1000.0;

/// Format the aircraft surface panel mesh (and optional wake panels) as an
/// ASCII AutoCAD DXF file containing `3DFACE` entities.
pub fn format_dxf(mesh: &AircraftMesh, include_wake: bool) -> String {
    let mut out = String::with_capacity(mesh.panels.len() * 180);

    // DXF header and ENTITIES section prologue (`write_dxf_header`, 0x401000)
    let _ = writeln!(out, "  0\nSECTION\n  2\nHEADER\n  0\nENDSEC");
    let _ = writeln!(out, "  0\nSECTION\n  2\nENTITIES");

    // Emit surface panels on layer `SURFACE` (`write_dxf_geometry_file`, 0x4014c7)
    for panel in &mesh.panels {
        let [p0, p1, p2, p3] = panel.corners;
        // Cyclic corner order (P0 -> P1 -> P3 -> P2) avoids bow-tie self-intersection
        write_3dface(&mut out, "SURFACE", p0, p1, p3, p2);

        // Mirror half-model across Z=0 so CAD viewers display the complete aircraft
        if mesh.symmetry > 0 {
            let m = |v: Vec3| Vec3::new(v.x, v.y, -v.z);
            write_3dface(&mut out, "SURFACE_SYM", m(p0), m(p2), m(p3), m(p1));
        }
    }

    if include_wake {
        for wp in &mesh.wake_panels {
            let [p0, p1, p2, p3] = wp.corners;
            write_3dface(&mut out, "WAKE", p0, p1, p3, p2);
        }
    }

    let _ = writeln!(out, "  0\nENDSEC\n  0\nEOF");
    out
}

/// Emit one DXF `3DFACE` entity scaled from meters to millimeters.
fn write_3dface(out: &mut String, layer: &str, v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3) {
    let _ = writeln!(out, "  0\n3DFACE\n  8\n{layer}");
    let _ = writeln!(
        out,
        " 10\n{:.4}\n 20\n{:.4}\n 30\n{:.4}",
        v0.x * METERS_TO_MM,
        v0.y * METERS_TO_MM,
        v0.z * METERS_TO_MM
    );
    let _ = writeln!(
        out,
        " 11\n{:.4}\n 21\n{:.4}\n 31\n{:.4}",
        v1.x * METERS_TO_MM,
        v1.y * METERS_TO_MM,
        v1.z * METERS_TO_MM
    );
    let _ = writeln!(
        out,
        " 12\n{:.4}\n 22\n{:.4}\n 32\n{:.4}",
        v2.x * METERS_TO_MM,
        v2.y * METERS_TO_MM,
        v2.z * METERS_TO_MM
    );
    let _ = writeln!(
        out,
        " 13\n{:.4}\n 23\n{:.4}\n 33\n{:.4}",
        v3.x * METERS_TO_MM,
        v3.y * METERS_TO_MM,
        v3.z * METERS_TO_MM
    );
}

/// Write the aircraft panel mesh to a DXF file at `path`.
pub fn write_dxf_file(path: &Path, mesh: &AircraftMesh, include_wake: bool) -> io::Result<()> {
    fs::write(path, format_dxf(mesh, include_wake))
}

/// Format native `Pansym98.exe` `grF == 3` DXF output (`write_dxf_header` `0x401000`
/// and `write_dxf_geometry_file` `0x4014c7`): omits the `HEADER` section, writes all
/// surface panels on layer `"0"` with handle `5/8` and color `200`, in millimeters.
pub fn format_dxf_native(mesh: &AircraftMesh) -> String {
    let mut out = String::with_capacity(mesh.panels.len() * 190);
    let _ = writeln!(out, "  0\nSECTION\n  2\nENTITIES");
    for panel in &mesh.panels {
        let [p0, p1, p2, p3] = panel.corners;
        let _ = writeln!(out, "  0\n3DFACE\n  5\n8\n  8\n0\n 62\n    200");
        for (idx, v) in [p0, p1, p3, p2].iter().enumerate() {
            let cx = 10 + idx;
            let cy = 20 + idx;
            let cz = 30 + idx;
            let _ = writeln!(
                out,
                " {cx}\n{:.4}\n {cy}\n{:.4}\n {cz}\n{:.4}",
                v.x * METERS_TO_MM,
                v.y * METERS_TO_MM,
                v.z * METERS_TO_MM
            );
        }
    }
    let _ = writeln!(out, "  0\nENDSEC\n  0\nEOF");
    out
}

/// Format native `Pansym98.exe` `grF == 2` `.geo` panel-geometry dump
/// (`panel_aero_calc_main` `0x402a50..0x402c40`):
/// header line + `(4*N, N, 1)` counts + `4*N` vertex coordinates + quad connectivity.
pub fn format_geo(mesh: &AircraftMesh) -> String {
    let n = mesh.panels.len();
    let n_verts = 4 * n;
    let mut out = String::with_capacity(n * 180);
    let _ = writeln!(out, "PANSYM98-RS                     PNSY98 11.98");
    let _ = writeln!(out, "{:6} {:6} {:6}", n_verts, n, 1);
    for p in &mesh.panels {
        for c in &p.corners {
            let _ = writeln!(out, "{:13.5}{:13.5}{:13.5}", c.x, c.y, c.z);
        }
    }
    let _ = writeln!(out, "   1 SURFACE");
    let _ = writeln!(out, "{:6}", n);
    for i in 0..n {
        let base = 4 * i + 1;
        let _ = writeln!(
            out,
            "{:6}{:6}{:6}{:6}{:6}",
            4,
            base,
            base + 1,
            base + 3,
            base + 2
        );
    }
    out
}

/// Write native `grF == 2` `.geo` geometry file at `path`.
pub fn write_geo_file(path: &Path, mesh: &AircraftMesh) -> io::Result<()> {
    fs::write(path, format_geo(mesh))
}
