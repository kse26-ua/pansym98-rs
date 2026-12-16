//! Command-line front-end for the standalone Rust `pansym98` aerodynamic solver.
//!
//! Supports two invocation modes:
//! 1. **Direct CLI mode**:
//!    `pansym98 path/to/case.in [-o out.ou] [--res res] [--dxf mesh.dxf] [--inviscid] [--quiet]`
//! 2. **Legacy interactive stdin mode** (compatible with original `Pansym98.exe` scripts):
//!    When invoked with no positional input file, reads the case stem from stdin
//!    (e.g. `printf "input\n\n" | pansym98`), loads `<stem>.in`, and writes
//!    `<stem>.ou` and `res` in the same directory.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use pansym98::model::ViscousMode;
use pansym98::output::dxf::{write_dxf_file, write_geo_file};
use pansym98::output::report::{write_ou_file, write_res_file};
use pansym98::run_case_file_with_options;
use pansym98::solver::SolveOptions;

fn print_usage() {
    eprintln!("pansym98 — Standalone Rust reimplementation of Pansym98.exe (3D panel-vortex solver)");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("  pansym98 <case.in> [OPTIONS]");
    eprintln!("  printf \"<stem>\\n\\n\" | pansym98        (legacy interactive mode)");
    eprintln!();
    eprintln!("OPTIONS:");
    eprintln!("  -o, --output <file.ou>     Write formatted .ou report (default: <stem>.ou)");
    eprintln!("  --res <file>               Write compact polar summary (default: res next to .ou)");
    eprintln!("  --dxf <file.dxf>           Export 3D panel mesh as AutoCAD DXF 3DFACE");
    eprintln!("  --dxf-wake                 Include wake panels in DXF export");
    eprintln!("  --inviscid                 Disable viscous boundary-layer closure (pure potential flow)");
    eprintln!("  --viscous-mode <mode>      Viscous BL engine: 'native' (BLAYER, default) or 'smooth'");
    eprintln!("  -q, --quiet                Suppress stdout summary table");
    eprintln!("  -h, --help                 Show this help message");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    let mut input_path: Option<PathBuf> = None;
    let mut ou_path: Option<PathBuf> = None;
    let mut res_path: Option<PathBuf> = None;
    let mut dxf_path: Option<PathBuf> = None;
    let mut dxf_wake = false;
    let mut enable_viscous = true;
    let mut viscous_mode = ViscousMode::NativeBlayer;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing argument after -o/--output");
                    process::exit(2);
                }
                ou_path = Some(PathBuf::from(&args[i]));
            }
            "--res" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing argument after --res");
                    process::exit(2);
                }
                res_path = Some(PathBuf::from(&args[i]));
            }
            "--dxf" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing argument after --dxf");
                    process::exit(2);
                }
                dxf_path = Some(PathBuf::from(&args[i]));
            }
            "--dxf-wake" => dxf_wake = true,
            "--inviscid" => enable_viscous = false,
            "--viscous-mode" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing argument after --viscous-mode");
                    process::exit(2);
                }
                viscous_mode = match args[i].as_str() {
                    "native" | "blayer" => ViscousMode::NativeBlayer,
                    "smooth" | "thwaites" => ViscousMode::SmoothIntegral,
                    other => {
                        eprintln!("error: unknown --viscous-mode '{other}' (expected 'native' or 'smooth')");
                        process::exit(2);
                    }
                };
            }
            "-q" | "--quiet" => quiet = true,
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{other}'");
                print_usage();
                process::exit(2);
            }
            positional => {
                input_path = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    // Legacy interactive stdin mode when no positional `.in` path is supplied
    let in_path = match input_path {
        Some(p) => p,
        None => {
            if !quiet {
                print!("Enter input file name (without .in extension): ");
                let _ = io::stdout().flush();
            }
            let stdin = io::stdin();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).is_err() || line.trim().is_empty() {
                eprintln!("error: no input file provided");
                process::exit(1);
            }
            let stem = line.trim();
            let candidate = PathBuf::from(stem);
            if candidate.extension().is_some() && candidate.exists() {
                candidate
            } else {
                PathBuf::from(format!("{stem}.in"))
            }
        }
    };

    let t0 = Instant::now();
    let opts = SolveOptions {
        enable_viscous,
        viscous_mode,
    };
    let run = match run_case_file_with_options(&in_path, opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error running '{}': {e}", in_path.display());
            process::exit(1);
        }
    };
    let elapsed = t0.elapsed();

    // Resolve output paths
    let out_ou = ou_path.unwrap_or_else(|| in_path.with_extension("ou"));
    let out_res = res_path.unwrap_or_else(|| {
        out_ou
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("res")
    });

    if let Err(e) = write_ou_file(&out_ou, &run.input, &run.mesh, &run.regimes) {
        eprintln!("error writing '{}': {e}", out_ou.display());
        process::exit(1);
    }
    if let Err(e) = write_res_file(&out_res, &run.regimes) {
        eprintln!("error writing '{}': {e}", out_res.display());
        process::exit(1);
    }

    // Optional `.pel` relaxed wake export (`neL != 0`, native `0x426c35`)
    if let Some(pel) = run.regimes.last().and_then(|r| r.pel_wake_text.as_ref()) {
        let pel_p = out_ou.with_extension("pel");
        if let Err(e) = std::fs::write(&pel_p, pel) {
            eprintln!("error writing PEL '{}': {e}", pel_p.display());
            process::exit(1);
        }
    }

    // Optional `.geo` export (`grF == 2`, native `0x402a50`)
    if run.input.config.graphics_mode == 2 {
        let geo_p = in_path.with_extension("geo");
        if let Err(e) = write_geo_file(&geo_p, &run.mesh) {
            eprintln!("error writing GEO '{}': {e}", geo_p.display());
            process::exit(1);
        }
    }

    // Optional DXF export (explicit `--dxf` flag or `grF == 3` in `.in`)
    let auto_dxf = if dxf_path.is_none() && run.input.config.graphics_mode == 3 {
        Some(in_path.with_extension("dxf"))
    } else {
        dxf_path
    };
    if let Some(dxf_p) = auto_dxf {
        if let Err(e) = write_dxf_file(&dxf_p, &run.mesh, dxf_wake) {
            eprintln!("error writing DXF '{}': {e}", dxf_p.display());
            process::exit(1);
        }
    }

    if !quiet {
        println!(
            "Pansym98-rs | {} | strips={} panels={} regimes={} | {:.3}s",
            run.input.config.title,
            run.mesh.strips.len(),
            run.mesh.panels.len(),
            run.regimes.len(),
            elapsed.as_secs_f64()
        );
        println!(
            "  {:>6} {:>7} {:>6} | {:>9} {:>9} {:>9} | {:>9} {:>9} {:>8} | {:>9} {:>9}",
            "Mach", "Alpha", "Beta", "CX", "CY", "MZ", "CXIND", "CYIND", "LAM_EF", "CX_TREN", "CX_SK-Y"
        );
        for sol in &run.regimes {
            println!(
                "  {:6.3} {:7.2} {:6.2} | {:+9.5} {:+9.5} {:+9.5} | {:9.5} {:+9.5} {:8.3} | {:9.5} {:9.5}",
                sol.regime.mach,
                sol.regime.alpha_deg,
                sol.regime.beta_deg,
                sol.body_coeffs[0],
                sol.body_coeffs[1],
                sol.body_coeffs[5],
                sol.cx_ind,
                sol.cy_ind,
                sol.lambda_eff,
                sol.cx_friction,
                sol.cx_sky,
            );
        }
        println!("Wrote {} and {}", out_ou.display(), out_res.display());
    }
}
