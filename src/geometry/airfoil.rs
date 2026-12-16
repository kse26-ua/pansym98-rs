//! Airfoil profile normalization, rotation, and thickness rescaling.
//!
//! Reconstructs `section_profile_normalize_emit` (native `0x43fd18..0x440be2`).

use crate::constants::DEG_PER_RAD_NATIVE;
use crate::model::AirfoilProfile;

/// Normalize a raw clockwise airfoil contour `(raw_x, raw_y)` (TE lower -> LE ->
/// TE upper) into `[0, 1]` chord coordinates, optionally scaling thickness
/// (`my_scale`), rotating about `(x_rot, 0)` by `fi_rot` degrees, and rescaling
/// maximum thickness to `cmax_pct` percent of chord (`0x440645..0x440be2`).
#[allow(clippy::too_many_arguments)]
pub fn normalize_airfoil(
    id: i32,
    name: String,
    raw_x: &[f64],
    raw_y: &[f64],
    my_scale: f64,
    x_rot: f64,
    fi_rot: f64,
    cmax_pct: Option<f64>,
) -> AirfoilProfile {
    let m = raw_x.len();
    assert_eq!(m, raw_y.len());

    // Pass 1: find raw X bounds and normalize + scale Y + rotate
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &xv in raw_x {
        if xv <= x_min {
            x_min = xv;
        }
        if xv > x_max {
            x_max = xv;
        }
    }
    let span1 = (x_max - x_min).max(1e-12);
    let theta = -fi_rot / DEG_PER_RAD_NATIVE;
    let (st, ct) = theta.sin_cos();

    let mut x1 = Vec::with_capacity(m);
    let mut y1 = Vec::with_capacity(m);
    for i in 0..m {
        let xn = (raw_x[i] - x_min) / span1;
        let yn = my_scale * raw_y[i] / span1;
        let xr = (xn - x_rot) * ct + x_rot - yn * st;
        let yr = (xn - x_rot) * st + yn * ct;
        x1.push(xr);
        y1.push(yr);
    }

    // Pass 2: re-normalize X into [0, 1] and locate leading-edge index (0x44088b)
    let mut x2_min = f64::INFINITY;
    let mut x2_max = f64::NEG_INFINITY;
    let mut le_index = 0usize;
    for (i, &xv) in x1.iter().enumerate() {
        if xv <= x2_min {
            x2_min = xv;
            le_index = i;
        }
        if xv > x2_max {
            x2_max = xv;
        }
    }
    let span2 = (x2_max - x2_min).max(1e-12);

    let x: Vec<f64> = x1.iter().map(|&v| (v - x2_min) / span2).collect();
    let mut y: Vec<f64> = y1.iter().map(|&v| v / span2).collect();

    // Optional Cmax thickness rescaling (0x440a00..0x440be0)
    if let Some(cmax) = cmax_pct {
        let half = m / 2;
        if half > 0 {
            let mut t_max = -1000.0_f64;
            for r in 0..half {
                let t = (y[r] - y[m - 1 - r]).abs();
                if t > t_max {
                    t_max = t;
                }
            }
            if t_max > 1e-12 {
                let ratio = (cmax / 100.0) / t_max;
                for r in 0..half {
                    let yl = y[r];
                    let yu = y[m - 1 - r];
                    let mid = 0.5 * (yu + yl);
                    let dt = 0.5 * (yu - yl) * ratio;
                    y[r] = mid - dt;
                    y[m - 1 - r] = mid + dt;
                }
            }
        }
    }

    AirfoilProfile {
        id,
        name,
        x,
        y,
        le_index,
    }
}

/// Apply 2D twist (`twist_deg`, positive nose-up) to a normalized airfoil and
/// re-normalize to `[0, 1]` chord before spline resampling (`0x42bd88`).
pub fn twist_airfoil(profile: &AirfoilProfile, twist_deg: f64) -> (Vec<f64>, Vec<f64>) {
    if twist_deg.abs() < 1e-12 {
        return (profile.x.clone(), profile.y.clone());
    }
    let alpha = -twist_deg / DEG_PER_RAD_NATIVE;
    let (sa, ca) = alpha.sin_cos();
    let m = profile.x.len();
    let mut xr = Vec::with_capacity(m);
    let mut yr = Vec::with_capacity(m);
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for i in 0..m {
        let xv = profile.x[i] * ca - profile.y[i] * sa;
        let yv = profile.x[i] * sa + profile.y[i] * ca;
        if xv < xmin {
            xmin = xv;
        }
        if xv > xmax {
            xmax = xv;
        }
        xr.push(xv);
        yr.push(yv);
    }
    let span = (xmax - xmin).max(1e-12);
    for i in 0..m {
        xr[i] = (xr[i] - xmin) / span;
        yr[i] /= span;
    }
    (xr, yr)
}
