//! Cartesian → spherical-harmonic transformation module.
//!
//! Supports l = 0..=4 (s/p/d/f/g shells).

pub mod cart2sph;

pub use cart2sph::{cart2sph_inplace, cart2sph_block, c2s_matrix_cm};
