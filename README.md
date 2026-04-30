# Ahmed Body Wake Analysis – MATLAB Scripts

This repository contains the MATLAB analysis scripts for the BEng Individual Project:

**"Coherent Structure Analysis of Ahmed Body Wake Using POD, SPOD, and DMD"**
University of Manchester, 2025–2026

## Script Overview

| Script | Method | Description |
|--------|--------|-------------|
| `A1_Data_Preprocessing.m` | Pre-processing | Two-pass parallel VTK read, spatial downsampling (4×), temporal mean removal |
| `A2_POD_Analysis.m` | POD | Snapshot SVD, modal energy decomposition, saves spatial modes and eigenvalues |
| `A3_POD_Orthonormality_Check.m` | POD Validation | Gram matrix G = Φᵀ Φ, verifies unit norm (Condition A) and orthogonality (Condition B) |
| `A4_SPOD_Analysis.m` | SPOD | Welch-based SPOD with Hamming window, two-pass strategy, Hermitian CSD |
| `A5_SPOD_Orthogonality_Check.m` | SPOD Validation | Hermitian Gram matrix G = Φᴴ Φ at 8 target Strouhal numbers |
| `A6_DMD_Analysis.m` | DMD | SVD-based DMD, reduced operator Ã, three-condition physical-mode filter |
| `A7_DMD_Validation.m` | DMD Validation | Rank sensitivity, eigenvalue unit circle, growth rate analysis |

## Data

The scripts operate on LES pressure data from an Ahmed body wake simulation (Re ≈ 3.4 × 10⁴).
Data files are not included in this repository due to size constraints.

## Reference

- Towne, A., Schmidt, O. T., & Colonius, T. (2018). Spectral proper orthogonal decomposition and its relationship to dynamic mode decomposition and resolvent analysis. *Journal of Fluid Mechanics*, 847, 821–867.
- Schmid, P. J. (2010). Dynamic mode decomposition of numerical and experimental data. *Journal of Fluid Mechanics*, 656, 5–28.
- Sirovich, L. (1987). Turbulence and the dynamics of coherent structures. *Quarterly of Applied Mathematics*, 45(3), 561–571.
