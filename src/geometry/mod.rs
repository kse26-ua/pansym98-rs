//! 3D aerodynamic geometry and surface panel mesh generation.

pub mod airfoil;
pub mod jet_mesh;
pub mod junction;
pub mod mesh;
pub mod normals;
pub mod spline;
pub mod transform;
pub mod wake;

pub use mesh::build_aircraft_mesh;
