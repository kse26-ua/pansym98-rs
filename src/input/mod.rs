//! Input parser module for `Pansym98` `.in` geometry and flight-regime files.

pub mod cards;

pub use cards::parse_input_str;

use std::fs;
use std::io;
use std::path::Path;

use crate::model::PansymInput;

/// Read and parse a `.in` file from disk.
pub fn parse_input_file(path: &Path) -> io::Result<PansymInput> {
    let bytes = fs::read(path)?;
    // Input files may contain Cyrillic comments in CP866/CP1251/UTF-8;
    // decode lossily so fixed ASCII numeric columns always parse cleanly.
    let text = String::from_utf8_lossy(&bytes);
    cards::parse_input_str(&text)
}
