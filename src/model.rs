//! Core aerodynamic and geometric domain types for the Pansym98 solver.
//!
//! Coordinate system convention (standard Russian aircraft body axes used
//! throughout `Pansym98.exe`):
//! - `+X`: downstream / aft (leading edge toward trailing edge),
//! - `+Y`: upward (normal to wing reference plane),
//! - `+Z`: starboard / right wingtip (symmetry plane is `Z = 0`).

/// A 3D Euclidean vector or point `(x, y, z)`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let n = self.norm();
        if n > 1.0e-15 {
            self.scale(1.0 / n)
        } else {
            Self::new(1.0, 0.0, 0.0)
        }
    }
}

/// Top-level control flags parsed from line 3 of a `.in` file
/// (`panel_aero_calc_main`, native `0x40235f..0x40256f`).
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Run title (line 1 of `.in`).
    pub title: String,
    /// `suM`: symmetry flag (`1` = half-model with Z=0 symmetry, `0` = input
    /// right half mirrored across Z=0, `<0` = full asymmetric model).
    pub symmetry: i32,
    /// `ekR`: ground-effect flag (`0` = free air, `1` = ground plane at `Y = -Hekr`).
    pub ground_effect: i32,
    /// `prN`: output verbosity (`0` summary, `1` +Cp/velocities, `2` +corners, `3` +normals).
    pub print_level: i32,
    /// `chR`: reference dimensions mode (`0` defaults, `<0` read row, `>0` read row + auto-area from element `chR`).
    pub ref_dims_mode: i32,
    /// `reG`: number of flight regimes to evaluate.
    pub regime_count: usize,
    /// `plV`: number of off-body velocity probe points.
    pub probe_count: usize,
    /// `reA`: gates skipping the reference-dimensions comment line (`reA == 1 && chR != 0`).
    pub read_comments: i32,
    /// `itR`: jet/wake outer iteration count.
    pub outer_iters: i32,
    /// `dsG`: reserved control flag.
    pub dsg: i32,
    /// `grF`: graphics export mode (`0` none, `1` geo+data, `2` geo+stop, `3` dxf+stop).
    pub graphics_mode: i32,
    /// `neL`: nonlinear wake rollup flag (`0` fixed wake, `1` rollup).
    pub nonlinear_wake: i32,
    /// `lnT`: streamline trace flag.
    pub streamline_flag: i32,
    /// `prH`: global aircraft shift/rotate card present (`!= 0`).
    pub global_transform_flag: i32,
    /// `viS`: viscous boundary-layer iteration count (after `|viS|`, `1 -> 6` normalization).
    pub viscous_iters: i32,
    /// Side-output flag set when raw `viS < 0`.
    pub side_output_flag: bool,
    /// Optional 15th control integer.
    pub extra_flag: i32,
}

/// Reference geometric dimensions and aerodynamic normalization constants
/// (native `0x40273d..0x4029b3`).
#[derive(Debug, Clone)]
pub struct RefDims {
    /// `Sk`: reference wing area (halved when `suM > 0` during post-assembly).
    pub ref_area: f64,
    /// `Bk`: mean aerodynamic chord (reference length for `MZ` and `Re`).
    pub ref_chord: f64,
    /// `Lk`: reference span (reference length for `MX` and `MY`).
    pub ref_span: f64,
    /// Moment reference center `(Xc, Yc, Zc)`.
    pub cg: Vec3,
    /// `rvr`: wake rollup / vortex-core scaling parameter.
    pub rvr: f64,
    /// `dp`: wake discretization step length.
    pub wake_step: f64,
    /// `xend`: downstream extent of discretized wake.
    pub wake_x_end: f64,
}

impl Default for RefDims {
    fn default() -> Self {
        Self {
            ref_area: 1.0,
            ref_chord: 1.0,
            ref_span: 1.0,
            cg: Vec3::default(),
            rvr: 1.0,
            wake_step: 1.0,
            wake_x_end: 1.0,
        }
    }
}

/// A 3-axis shift and Euler rotation card (`XmD..FIz`, native `0x433e96` / `0x43aa85`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RigidTransform {
    /// Translation `(XmD, YmD, ZmD)` applied before rotation.
    pub offset: Vec3,
    /// Rotation pivot `(XmR, YmR, ZmR)`.
    pub pivot: Vec3,
    /// Euler angles in degrees `(FIx, FIy, FIz)` applied in X -> Y -> Z order.
    pub angles_deg: Vec3,
}

/// Normalized 2D airfoil profile stored in clockwise contour order:
/// lower TE -> LE -> upper TE (`section_profile_normalize_emit`, native `0x43fd18`).
#[derive(Debug, Clone)]
pub struct AirfoilProfile {
    /// 1-based airfoil identifier `NP`.
    pub id: i32,
    pub name: String,
    /// Contour `x/c` coordinates in `[0, 1]`, length `M`.
    pub x: Vec<f64>,
    /// Contour `y/c` coordinates, length `M`.
    pub y: Vec<f64>,
    /// 0-based index of the leading edge (`min x`).
    pub le_index: usize,
}

/// One spanwise defining section of a wing element (`IT = 2`).
#[derive(Debug, Clone)]
pub struct WingSectionDef {
    /// Airfoil ID `NP` (negative suppresses local dihedral roll).
    pub airfoil_id: i32,
    /// Leading-edge coordinates `(Xm, Ym, Zm)`.
    pub le: Vec3,
    /// Trailing-edge coordinates (for `|IB| == 1`; otherwise `le + (chord, 0, 0)`).
    pub te: Vec3,
    /// Section chord length `Ch`.
    pub chord: f64,
    /// Geometric incidence/twist angle `Fi` in degrees (positive nose-up).
    pub twist_deg: f64,
}

/// Raw parsed wing element specification (`IT = 2`, native `0x42b357`).
#[derive(Debug, Clone)]
pub struct WingElement {
    pub id: i32,
    pub name: String,
    pub ib: i32,
    /// Panel/lifting type `IME`: `1` = closed lifting wing, `2` = thin camber surface, `3` = non-lifting.
    pub ime: i32,
    /// Wake panels per strip `NL`.
    pub wake_panels: usize,
    /// Raw chordwise count `NU` (`<0` cosine, `>100` fractional cosine, `0` copy airfoil, `1..=100` explicit).
    pub nu_raw: i32,
    /// Explicit chordwise `x/c` stations when `1 <= nu_raw <= 100`.
    pub chord_stations: Vec<f64>,
    /// Spanwise defining sections.
    pub sections: Vec<WingSectionDef>,
    /// Optional scale `(XM, YM, ZM)` when `IM != 0`.
    pub scale: Option<Vec3>,
    /// Optional rigid shift/rotation when `IP != 0`.
    pub transform: Option<RigidTransform>,
    /// Optional spanwise re-interpolation fractions `z%` in `[0, 1]` when `II != 0`.
    pub span_fractions: Option<Vec<f64>>,
    /// Side-edge wake shedding flag `IBO` (`0`=TE only, `1`=left, `2`=right, `3`=both).
    pub ibo: i32,
    /// Symmetry-plane fin flag `FIN` (`>=1` skips Z=0 mirroring).
    pub fin: i32,
    /// Element-coupling / intersection count `ICO` (`>0` enables wing-fuselage junction).
    pub ico: i32,
    /// Coupled element IDs `NCOE(1..3)`.
    pub ncoe: [i32; 3],
}

/// Raw parsed fuselage element specification (`IT = 1`, native `0x432360`).
#[derive(Debug, Clone)]
pub struct FuselageElement {
    pub id: i32,
    pub name: String,
    pub ib: i32,
    pub ime: i32,
    pub ns: usize,
    pub nu: usize,
    /// Raw 3D cross-section points: `sections[s][j]` for `s in 0..ns`, `j in 0..nu`.
    pub sections: Vec<Vec<Vec3>>,
    /// Optional axial re-slicing stations (`II != 0 && NI != 0`).
    pub axial_stations: Option<(i32, Vec<f64>)>,
    /// Optional circumferential resampling (`UI`, `NL`).
    pub circ_resample: Option<(i32, usize)>,
    pub scale: Option<Vec3>,
    pub transform: Option<RigidTransform>,
    pub fin: i32,
    /// Element-coupling / intersection count `ICO`.
    pub ico: i32,
    /// Coupled element IDs `NCOE(1..3)`.
    pub ncoe: [i32; 3],
}

/// Element specification enum in order of appearance in `.in`.
#[derive(Debug, Clone)]
pub enum ElementSpec {
    Wing(WingElement),
    Fuselage(FuselageElement),
    /// `IT = 3`: Ring / nacelle / shroud element (`point_row_interpolation_driver`, `0x42f99e`).
    Nacelle(NacelleElement),
    /// `IT = 4`: Jet / propeller slipstream streamtube (`geometry_record_writer`, `0x42e065`).
    Jet(JetElement),
}

/// Raw parsed nacelle / annular shroud element (`IT = 3`, native `0x42f99e`).
#[derive(Debug, Clone)]
pub struct NacelleElement {
    pub id: i32,
    pub name: String,
    pub ib: i32,
    pub ime: i32,
    pub ns: usize,
    pub nu: usize,
    pub wake_panels: usize,
    pub sections: Vec<Vec<Vec3>>,
    pub scale: Option<Vec3>,
    pub transform: Option<RigidTransform>,
    pub fin: i32,
    pub ico: i32,
    pub ncoe: [i32; 3],
    pub ibo: i32,
}

/// Raw parsed jet / propeller slipstream streamtube element (`IT = 4`, native `0x42e065`).
#[derive(Debug, Clone)]
pub struct JetElement {
    pub id: i32,
    pub name: String,
    /// `IB`: `0` = polygonal nozzle contour, `!= 0` = circular nozzle.
    pub ib: i32,
    /// Axial station count (`|NS|`).
    pub n_axial: usize,
    /// Circumferential panel count (`NU`).
    pub n_circ: usize,
    /// Optional linked nacelle element ID (`ICO`).
    pub linked_nacelle_id: i32,
    /// Jet-to-freestream density ratio `rho_jet / rho_inf` (`0x2607ff8`).
    pub rho_ratio: f64,
    /// Dimensionless jet exit velocity `V_jet / V_ref` (`0x2608010`).
    pub jet_velocity: f64,
    /// Nozzle center `(x0, y0, z0)`.
    pub origin: Vec3,
    /// Nozzle radius (for circular contour).
    pub radius: f64,
    /// Streamtube finite marching length.
    pub length: f64,
    /// Optional explicit axial fractions in `[0, 1]`.
    pub axial_stations: Vec<f64>,
    /// Optional explicit nozzle contour points (when `ib == 0`).
    pub contour: Vec<Vec3>,
    /// Optional actuator-disk radial swirl/load spline table (`(r, val)`).
    pub disk_profile: Vec<(f64, f64)>,
    pub scale: Option<Vec3>,
    pub transform: Option<RigidTransform>,
}

/// Streamline / contour band specification read per regime when `lnT != 0`
/// (`contour_band_driver`, native `0x42558c`).
#[derive(Debug, Clone)]
pub struct StreamlineBandSpec {
    pub n_streamlines: usize,
    pub n_x_stations: usize,
    pub dir_sign: f64,
    pub x_start: f64,
    pub x_end: f64,
    pub dx_step: f64,
    pub step_scale: f64,
    pub tol: f64,
    pub y_init: Vec<f64>,
    pub z_init: Vec<f64>,
}

/// Selection of viscous boundary-layer closure engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViscousMode {
    /// Exact port of native `Pansym98.exe` hybrid NASA TN D-5681 `BLAYER`
    /// (Cohen–Reshotko laminar + Schlichting–Ulrich–Granville transition +
    /// Nash–Macdonald 1966 turbulent + BGK TE ramp + compressible Squire–Young,
    /// `0x41062a` & `0x419a85..0x421942`).
    #[default]
    NativeBlayer,
    /// Smooth modern Thwaites + Michel + Head + Ludwieg–Tillmann closure
    /// (robust against 1998 Fortran `FIN = 1` / sharp-LE instabilities).
    SmoothIntegral,
}

/// One aerodynamic flight regime (`Mach, Alf, Beta, Hekr, W1, W2, V8, Reinol`)
/// plus optional per-regime `plV` probe points and `lnT` streamline bands.
#[derive(Debug, Clone)]
pub struct FlightRegime {
    pub mach: f64,
    pub alpha_deg: f64,
    pub beta_deg: f64,
    pub ground_height: f64,
    pub w1: f64,
    pub w2: f64,
    pub v8: f64,
    /// Raw `Reinol` value from `.in` (in millions; sign encodes fixed-transition flag).
    pub reynolds_millions: f64,
    /// Optional off-body velocity probe points `(x, y, z)` read when `plV > 0` (`0x4267a4`).
    pub probes: Vec<Vec3>,
    /// Optional streamline band specs read when `lnT > 0` (`0x42558c`).
    pub streamline_bands: Vec<StreamlineBandSpec>,
}

/// Complete parsed `.in` problem definition prior to 3D panel meshing.
#[derive(Debug, Clone)]
pub struct PansymInput {
    pub config: RunConfig,
    pub ref_dims: RefDims,
    pub airfoils: Vec<AirfoilProfile>,
    pub elements: Vec<ElementSpec>,
    /// `ANGPEL` initial wake inclination in degrees.
    pub wake_angle_deg: f64,
    /// `ANGPEL` auxiliary wake vector `(3)` values.
    pub wake_aux_vec: Vec3,
    /// Optional global aircraft shift/rotation (`prH != 0`).
    pub global_transform: Option<RigidTransform>,
    /// `KRIGHTS` flags (5 ints).
    pub krights: [i32; 5],
    /// Sequence of flight regimes.
    pub regimes: Vec<FlightRegime>,
}

/// A single quadrilateral surface panel with its 4 corners and geometric properties.
///
/// Corner ordering matches `network_geometry` (`0x2673900`):
/// - `corners[0]` (`P0`): inboard-front,
/// - `corners[1]` (`P1`): outboard-front,
/// - `corners[2]` (`P2`): inboard-rear,
/// - `corners[3]` (`P3`): outboard-rear.
#[derive(Debug, Clone, Copy)]
pub struct Panel {
    pub corners: [Vec3; 4],
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f64,
    /// Chordwise mid-edge vector length `|d1|`.
    pub chord_len: f64,
    /// Spanwise mid-edge vector length `|d2|`.
    pub span_len: f64,
    /// Index of owning strip (`0`-based).
    pub strip_idx: usize,
    /// Index of panel within its strip (`0`-based).
    pub local_idx: usize,
    /// `true` if this panel lies on the lower surface of a closed (`IME=1`) lifting strip.
    pub is_lower_surface: bool,
}

/// Surface/lifting classification of a strip (`IBLOCK`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripKind {
    /// `IME = 1`: Closed thick lifting wing strip (upper + lower panels; Kutta condition at TE).
    LiftingClosed,
    /// `IME = 2`: Thin camber lifting surface strip (Kutta condition at TE).
    LiftingThin,
    /// `IME = 3`: Non-lifting body/fuselage/tip-cap strip (source-only / zero circulation).
    NonLifting,
}

/// One spanwise strip (`IBLOCK`) in the assembled aircraft panel mesh.
#[derive(Debug, Clone)]
pub struct Strip {
    /// 1-based `IBLOCK` number.
    pub id: usize,
    /// Owning element ID (`|NE|`).
    pub element_id: i32,
    pub kind: StripKind,
    /// `KGSS` tag (`1` = wing/lifting, `3` = body/non-lifting).
    pub kgss: i32,
    /// Number of wake panels attached behind this strip (`NL`, `0` if non-lifting).
    pub wake_panel_count: usize,
    /// Range `[panel_start .. panel_start + panel_count)` in `AircraftMesh::panels`.
    pub panel_start: usize,
    pub panel_count: usize,
    /// Reference planform area of this strip (`AREA` in `.ou` header).
    pub strip_area: f64,
    /// Local chord length of this strip.
    pub chord: f64,
    /// Trailing-edge midpoint `(XB, YB, ZB)` for lifting-strip reporting and wake seeding.
    pub te_mid: Vec3,
    /// Leading-edge midpoint of this strip (local moment origin for lifting strips).
    pub le_mid: Vec3,
    /// Reference point `(XB, YB, ZB)` reported in `NBL` Table 2 (`te_mid` for `KGSS=1`,
    /// closing-panel centroid for `KGSS=3`).
    pub nbl_ref_pt: Vec3,
    /// Local reference origin for `NBL` Table 2 moments `(MX, MY, MZ)`.
    pub local_moment_origin: Vec3,
    /// Spanwise width `dz` (or arc width `sqrt(dy^2 + dz^2)`) of this strip.
    pub span_width: f64,
    /// `true` if created by Z=0 symmetry mirroring (`suM == 0`).
    pub is_mirrored: bool,
    /// `FIN` flag inherited from parent element.
    pub fin: i32,
    /// Side-edge wake shedding flag `IBO` inherited from parent wing element (`0..3`).
    pub ibo: i32,
    /// Optional wing-body carry-through virtual strip extruded from the fuselage-wing
    /// junction curve inward to `Z = 0` (`PANEL_TABLE` at `0x1DC3C18`, native `0x43e3a6`).
    ///
    /// Carries bound vorticity (no sources) and trailing wake filaments so that
    /// circulation at the fuselage skin continues smoothly across the body instead
    /// of shedding a spurious root vortex at the fuselage wall (`0x407ff1..0x4087ec`).
    pub carry_through_quads: Option<Vec<[Vec3; 4]>>,
}

/// One wake quadrilateral panel shed downstream of a lifting strip's trailing edge.
#[derive(Debug, Clone, Copy)]
pub struct WakePanel {
    pub corners: [Vec3; 4],
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f64,
    /// Owning lifting strip index (`0`-based).
    pub strip_idx: usize,
}

/// Native filament type selector (`network_type_selectors` @ `0x2608158`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WakeFilamentKind {
    /// Type `0`: standard free trailing-edge filament (all finite segments relax).
    #[default]
    Free,
    /// Type `1`: rigid linear ray (skipped during nonlinear rollup).
    Rigid,
    /// Type `2`: carry-through inboard filament at `Z = 0` (first segment locked).
    FirstSegLocked,
    /// Type `3`: merged/anchored filament synced to `sync_source_idx` (`0x444ae2`).
    MergedSync,
    /// Type `10`: carry-through outboard filament at fuselage skin (rigid).
    CarryOutboard,
    /// Type `40`: left side-edge shed filament (`IBO = 1` or `3`).
    SideEdgeLeft,
    /// Type `50`: right side-edge shed filament (`IBO = 2` or `3`).
    SideEdgeRight,
}

/// A trailing vortex filament shed from a lifting strip corner (`0x43f39f`).
#[derive(Debug, Clone)]
pub struct WakeFilament {
    pub points: Vec<Vec3>,
    pub strip_idx: usize,
    /// Native filament type code controlling nonlinear rollup behavior.
    pub kind: WakeFilamentKind,
    /// Source filament index when `kind == WakeFilamentKind::MergedSync`.
    pub sync_source_idx: Option<usize>,
}

/// One quadrilateral panel on an `IT = 4` jet / propeller slipstream boundary
/// (`0x42e065`, `0x43eea6`, `0x4157a7`).
#[derive(Debug, Clone, Copy)]
pub struct JetPanel {
    pub corners: [Vec3; 4],
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f64,
    /// Tangential vortex-sheet density `lambda` (`0xd81038`).
    pub lambda: f64,
    /// Compressibility/entrainment source density `mu` (`0xd82fd0`).
    pub mu: f64,
    /// Streamwise vortex carry integrated along generator (`0xd84c68`).
    pub carry: f64,
}

/// Discretized 3D jet / propeller slipstream streamtube mesh (`IT = 4`).
#[derive(Debug, Clone)]
pub struct JetStreamtubeMesh {
    pub element_id: i32,
    pub n_axial: usize,
    pub n_circ: usize,
    pub rho_ratio: f64,
    pub jet_velocity: f64,
    pub origin: Vec3,
    pub radius: f64,
    /// Downstream far-field jet axis unit vector (`0x2673478`).
    pub axis: Vec3,
    /// Structured grid nodes `nodes[i_axial][j_circ]` (`(n_axial + 1) x (n_circ + 1)`).
    pub nodes: Vec<Vec<Vec3>>,
    /// Surface panels (`n_axial * n_circ`).
    pub panels: Vec<JetPanel>,
    /// Actuator-disk ring doublet/source strengths (`0xd7f860`).
    pub disk_strengths: Vec<f64>,
}

/// Complete assembled 3D panel mesh of the aircraft ready for AIC construction.
#[derive(Debug, Clone)]
pub struct AircraftMesh {
    pub panels: Vec<Panel>,
    pub strips: Vec<Strip>,
    pub wake_panels: Vec<WakePanel>,
    pub wake_filaments: Vec<WakeFilament>,
    /// Per-strip `(inboard_filament_idx, outboard_filament_idx)` for lifting strips.
    pub strip_wake_links: Vec<Option<(usize, usize)>>,
    /// Per-strip `(inboard_filament_idx, outboard_filament_idx)` for wing-body
    /// carry-through virtual strips (`element_records_b/d` at `0x1DCAE54`, native `0x429dbd`).
    pub carry_through_wake_links: Vec<Option<(usize, usize)>>,
    /// Effective reference dimensions after `chR > 0` planform calculation and `suM > 0` halving.
    pub ref_dims: RefDims,
    /// Effective symmetry flag (`1` = half-model with Z=0 image, `0` = full explicit mesh).
    pub symmetry: i32,
    /// Angle offsets `(FIx, FIy, FIz)` in degrees from `prH != 0` (`0x2673440..50`),
    /// subtracted from reported `ALPHA`/`BETA` in `.ou` (`0x4223f8:685`).
    pub angle_report_offset: Vec3,
    /// Auxiliary wake vector after optional `prH` transform (`0x676800..10`).
    pub wake_aux_vec: Vec3,
    /// Optional `IT = 4` jet / propeller slipstream meshes coupled when `itR != 0`.
    pub jets: Vec<JetStreamtubeMesh>,
}

/// Off-body velocity probe output row (`point_plane_report`, native `0x4267a4`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbeResult {
    pub point: Vec3,
    pub velocity: Vec3,
    pub cp: f64,
    /// Perturbation velocity `(vx + cos(alpha), vy + sin(alpha), vz)` matching native cols 8..10.
    pub shifted_vel: Vec3,
    /// Direction cosine angles `(acos(vx/|V|), acos(vy/|V|), acos(vz/|V|))` in degrees.
    pub angles_deg: Vec3,
}

/// Traced streamline points for one `lnT` contour band pass (`contour_band_driver`, `0x42558c`).
#[derive(Debug, Clone, Default)]
pub struct StreamlineBandResult {
    /// `lines[streamline_idx]` holds `(x, y, z)` coordinates along that streamline.
    pub lines: Vec<Vec<Vec3>>,
}

/// Per-panel aerodynamic solution at a single flight regime.
#[derive(Debug, Clone, Copy, Default)]
pub struct PanelFlow {
    /// Total surface velocity vector `(U, V, W)` normalized by `V_inf`.
    pub velocity: Vec3,
    /// Surface pressure coefficient `Cp`.
    pub cp: f64,
    /// Residual normal velocity `Vn = V . n` (should be `~0` by boundary condition).
    pub vn: f64,
    /// Solved panel singularity strength (source/doublet unknown).
    pub strength: f64,
}

/// Per-strip aerodynamic summary (`NBL` Table 1 & Table 2 and Trefftz-plane rows in `.ou`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StripAero {
    pub strip_id: usize,
    pub kgss: i32,
    pub area: f64,
    pub chord: f64,
    pub te_mid: Vec3,
    /// Strip report point `(XB, YB, ZB)` printed in `NBL` Table 2.
    pub ref_pt: Vec3,
    /// Integrated strip force/q vector `(X, Y, Z)` printed in `NBL` Table 1 (`m^2`).
    pub force_xyz: Vec3,
    /// Strip moment contribution about global CG `(MX, MY, MZ)` printed in `NBL` Table 1.
    pub moment_cg: Vec3,
    /// Local strip moment `(MX, MY, MZ)` about strip reference origin printed in `NBL` Table 2.
    pub moment_local: Vec3,
    /// Resultant strip force/q norm `CN = sqrt(X^2 + Y^2 + Z^2)` printed in `NBL` Table 2.
    pub nbl_cn: f64,
    pub cx: f64,
    pub cy: f64,
    pub cz: f64,
    pub mx: f64,
    pub my: f64,
    pub mz: f64,
    /// Dimensionless strip resultant force coefficient `sqrt(cx^2 + cy^2 + cz^2)`.
    pub cn: f64,
    /// Strip bound circulation `GVOR` used in Trefftz-plane induced drag.
    pub gvor: f64,
    /// Trefftz-plane induced drag contribution `X` and lift contribution `Y`.
    pub ind_x: f64,
    pub ind_y: f64,
}

/// Snapshot of the initial inviscid pass before viscous boundary-layer iterations (`viS > 0`).
#[derive(Debug, Clone)]
pub struct InviscidPassSnapshot {
    pub solver_iters: usize,
    pub solver_residual: f64,
    pub body_coeffs: [f64; 6],
    pub wind_coeffs: [f64; 6],
    pub cx_ind: f64,
    pub cy_ind: f64,
    pub lambda_eff: f64,
    pub cx_total_prof: f64,
    pub panel_flows: Vec<PanelFlow>,
    pub strip_aero: Vec<StripAero>,
}

/// One viscous coupling iteration summary (`WQZKIJ ZAHOD NOMER k` in `.ou`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ViscousIterRecord {
    pub iter: usize,
    pub solver_iters: usize,
    pub solver_residual: f64,
    pub body_coeffs: [f64; 6],
    pub wind_coeffs: [f64; 6],
    pub cx_friction: f64,
    pub cx_sky: f64,
}

/// Complete aerodynamic results for one flight regime.
#[derive(Debug, Clone)]
pub struct RegimeSolution {
    pub regime: FlightRegime,
    /// Body-axis coefficients `(CX, CY, CZ, MX, MY, MZ)`.
    pub body_coeffs: [f64; 6],
    /// Wind-axis coefficients `(CXV, CYV, CZV, MXV, MYV, MZV)`.
    pub wind_coeffs: [f64; 6],
    /// Skin-friction drag coefficient `CX_TREN`.
    pub cx_friction: f64,
    /// Secondary/compressibility drag `CX_SK-Y`.
    pub cx_sky: f64,
    /// Trefftz-plane induced drag `CXIND`.
    pub cx_ind: f64,
    /// Trefftz-plane lift `CYIND`.
    pub cy_ind: f64,
    /// Effective aspect ratio `LAMBDAEF`.
    pub lambda_eff: f64,
    /// Combined `Cxind + profile drag`.
    pub cx_total_prof: f64,
    pub panel_flows: Vec<PanelFlow>,
    pub strip_aero: Vec<StripAero>,
    pub solver_iters: usize,
    pub solver_residual: f64,
    /// Initial inviscid pass snapshot (populated when viscous coupling runs with `viS != 0`).
    pub inviscid_pass: Option<Box<InviscidPassSnapshot>>,
    /// Per-iteration viscous convergence history (`WQZKIJ ZAHOD NOMER 1..viS`).
    pub viscous_history: Vec<ViscousIterRecord>,
    /// Off-body velocity probe results (`plV > 0`, `0x4267a4`).
    pub probe_results: Vec<ProbeResult>,
    /// Streamline band trace results (`lnT > 0`, `0x42558c`).
    pub streamline_results: Vec<StreamlineBandResult>,
    /// Optional `.pel` relaxed wake ribbon text (`neL != 0`, `0x426c35`).
    pub pel_wake_text: Option<String>,
}
