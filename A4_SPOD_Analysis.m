%% =========================================================
%% Appendix A4 – Spectral Proper Orthogonal Decomposition (SPOD)
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Method: Welch-based SPOD  (Towne, Schmidt & Colonius 2018)
%%
%% The snapshot matrix X [N_space x N_t] is segmented into
%% nBlocks overlapping windows of length nDFT.  A Hamming window
%% is applied to each segment to reduce spectral leakage.
%% At each frequency bin f_k, the cross-spectral density (CSD)
%% matrix is formed and diagonalised to obtain the SPOD modes:
%%
%%   C_f = (Q_f)^H * Q_f / n_blocks     [n_blocks x n_blocks]
%%   [V, D] = eig(C_f)                  eigendecomposition
%%   Phi_k  = Q_f * V_k / sqrt(n_blocks * lambda_k)   [N_space x 1]
%%
%% Two-pass strategy:
%%   Pass 1 – Sweep all frequency bins; record total SPOD energy
%%            spectrum and identify the n_freq_save dominant bins.
%%   Pass 2 – Recompute full eigenmodes only at dominant bins.
%%
%% Output: SPOD modes saved in SPOD_results_mean_removed.mat
%% =========================================================

clear; close all; clc;

%% --- 1. Load data ---
data_folder = 'E:\Individual Project\MATLAB data';
data_file   = fullfile(data_folder, 'X_global_MEAN_REMOVED_spatial_4x.mat');
load(data_file, 'X_global', 'time_steps');

N_space = size(X_global, 1);
N_t     = size(X_global, 2);

%% --- 2. SPOD parameters ---
dt       = (time_steps(end) - time_steps(1)) / (N_t - 1);
fs       = 1 / dt;                   % sampling frequency (Hz)
nDFT     = 512;                      % DFT window length (samples)
nOverlap = nDFT / 2;                 % 50% overlap between windows
window   = hamming(nDFT);            % Hamming window vector

% Ahmed body reference quantities for Strouhal number
H_char = 0.072;   U_ref = 6.9;      % m,  m/s

nBlocks       = floor((N_t - nOverlap) / (nDFT - nOverlap));
nFreq         = floor(nDFT/2) + 1;
freq          = (0:nFreq-1) * fs / nDFT;   % one-sided frequency axis (Hz)
n_freq_save   = 20;    % number of dominant bins retained from Pass 1
n_modes_save  = 20;    % SPOD modes saved per dominant bin

%% --- 3. Pass 1 – Full-spectrum energy sweep ---
% For each frequency bin, form Q_f [N_space x nBlocks] by stacking
% the DFT coefficients at that bin from every Welch segment.
% The CSD matrix C_f is assembled and its eigenvalues are summed
% to give the total SPOD energy at that frequency.
energy_spectrum = zeros(1, nFreq);

for fi = 1:nFreq
    Q_f = zeros(N_space, nBlocks, 'single');
    for b = 1:nBlocks
        i1 = (b-1)*(nDFT - nOverlap) + 1;
        i2 = i1 + nDFT - 1;
        if i2 > N_t, break; end
        qfft = fft(X_global(:, i1:i2) .* window', nDFT, 2);
        Q_f(:, b) = qfft(:, fi);
    end
    % CSD matrix: C_f = Q_f^H * Q_f / nBlocks  (Hermitian, [nBlocks x nBlocks])
    C_f = (double(Q_f)' * double(Q_f)) / nBlocks;
    energy_spectrum(fi) = sum(max(real(eig(C_f)), 0));
end

% Select the n_freq_save bins with highest energy
[~, top_idx] = maxk(energy_spectrum, n_freq_save);
dominant_bins = sort(top_idx);

%% --- 4. Pass 2 – SPOD eigenmodes at dominant frequency bins ---
% For each dominant bin, recompute Q_f and solve the eigenvalue
% problem to obtain the normalised SPOD spatial modes.
SPOD_modes  = zeros(N_space, n_modes_save, n_freq_save, 'single');
SPOD_lambda = zeros(n_modes_save, n_freq_save);

target_St_H = [0, 0.041, 0.082, 0.102, 0.204, 0.245, 0.51, 0.999];

for si = 1:n_freq_save
    fi = dominant_bins(si);
    Q_f           = zeros(N_space, nBlocks, 'single');
    n_used_blocks = 0;

    for b = 1:nBlocks
        i1 = (b-1)*(nDFT - nOverlap) + 1;
        i2 = i1 + nDFT - 1;
        if i2 > N_t, break; end
        qfft = fft(X_global(:, i1:i2) .* window', nDFT, 2);
        Q_f(:, b)     = qfft(:, fi);
        n_used_blocks = n_used_blocks + 1;
    end

    Q_f = Q_f(:, 1:n_used_blocks);                      % trim unused columns
    C_f = (double(Q_f)' * double(Q_f)) / n_used_blocks; % Hermitian CSD

    [V_f, D_f]      = eig(C_f);
    [lam, si_sort]  = sort(real(diag(D_f)), 'descend');
    V_f             = V_f(:, si_sort);
    lam             = max(lam, 0);                       % clamp rounding errors

    % Compute and normalise SPOD modes:
    % Phi_k = Q_f * v_k / sqrt(n_used_blocks * lambda_k)
    % ensures  Phi_k^H * Phi_k = 1  (unit-norm orthonormal modes)
    n_save = min(n_modes_save, size(V_f, 2));
    Phi_f  = double(Q_f) * V_f(:, 1:n_save);

    for k = 1:n_save
        nrm = sqrt(n_used_blocks * lam(k));
        if nrm > 1e-12
            Phi_f(:, k) = Phi_f(:, k) / nrm;
        end
    end

    SPOD_modes(:, :, si)  = single(Phi_f);
    SPOD_lambda(1:n_save, si) = lam(1:n_save);
end

%% --- 5. Save results ---
out_file = fullfile(data_folder, 'SPOD_results_mean_removed.mat');
dom_freq = freq(dominant_bins);
save(out_file, 'SPOD_modes','SPOD_lambda','dom_freq','freq', ...
     'energy_spectrum','nDFT','nOverlap','nBlocks','fs', ...
     'H_char','U_ref','-v7.3');
fprintf('SPOD results saved: %s\n', out_file);
