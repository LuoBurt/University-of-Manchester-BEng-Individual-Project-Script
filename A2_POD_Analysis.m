%% =========================================================
%% Appendix A2 – Proper Orthogonal Decomposition (POD)
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Method: snapshot-method SVD  (Sirovich 1987)
%%   [U, S, V] = svd(X)   where X = [N_space x N_t]
%%   POD spatial modes  : Phi_k = U_k          [N_space x 1]
%%   POD eigenvalues    : lambda_k = sigma_k^2
%%   Temporal coefficients: a_k(t) = sigma_k * V_k(t)
%%
%% The mean-removed snapshot matrix X_global is loaded directly;
%% no further pre-processing is applied in this script.
%%
%% Output: POD_frequency_analysis_MR.mat
%%         Variables: Phi [N_space x r], lambda [r x 1]
%% =========================================================

clear; close all; clc;

%% --- 1. Load mean-removed snapshot matrix ---
data_folder = 'E:\Individual Project\MATLAB data';
data_file   = fullfile(data_folder, 'X_global_MEAN_REMOVED_spatial_4x.mat');

mo          = matfile(data_file);
info        = whos(mo, 'X_global');
N_space     = info.size(1);
N_t         = info.size(2);

% Load metadata
md = load(data_file, 'time_steps','plane_suffixes', ...
          'plane_start_idx','plane_end_idx','plane_num_nodes');
time_steps = md.time_steps;

% Load X_global in chunks to avoid out-of-memory
chunk_size = 1000;
n_chunks   = ceil(N_t / chunk_size);
X_full     = zeros(N_space, N_t, 'single');
for ci = 1:n_chunks
    i1 = (ci-1)*chunk_size + 1;
    i2 = min(ci*chunk_size, N_t);
    X_full(:, i1:i2) = mo.X_global(:, i1:i2);
end

fprintf('Data loaded: [%d x %d]  (%.2f GB)\n', N_space, N_t, ...
        numel(X_full)*4/1e9);

%% --- 2. POD via economy SVD ---
% The economy SVD decomposes X = U * S * V' where:
%   U  [N_space x r] – left singular vectors  = POD spatial modes
%   S  [r x r]       – diagonal of singular values sigma_k
%   V  [N_t x r]     – right singular vectors = normalised temporal modes
%   r  = min(N_space, N_t)
%
% For N_space >> N_t (typical in CFD), compute via the gram matrix
% of snapshots C = X'X [N_t x N_t] to reduce cost (snapshot method).

n_modes = 200;   % number of modes retained

fprintf('Computing SVD (r = %d)...\n', n_modes);
tic;
[U, S, ~] = svds(double(X_full), n_modes);   % economy SVD, top n_modes
t_svd = toc;
fprintf('SVD complete in %.1f s\n', t_svd);

Phi    = single(U);                     % POD spatial modes [N_space x n_modes]
sigma  = diag(S);                       % singular values   [n_modes x 1]
lambda = sigma.^2;                      % eigenvalues (modal energy)

%% --- 3. Energy analysis ---
total_energy   = sum(lambda);
energy_pct     = lambda / total_energy * 100;
cum_energy     = cumsum(energy_pct);

r90 = find(cum_energy >= 90, 1);
r95 = find(cum_energy >= 95, 1);
r99 = find(cum_energy >= 99, 1);

fprintf('\nModal energy summary:\n');
fprintf('  r90 = %d modes  (90%% cumulative energy)\n', r90);
fprintf('  r95 = %d modes  (95%% cumulative energy)\n', r95);
fprintf('  r99 = %d modes  (99%% cumulative energy)\n', r99);
fprintf('  Mode 1 energy fraction: %.2f%%\n', energy_pct(1));

%% --- 4. Save results ---
output_file  = fullfile(data_folder, 'POD_frequency_analysis_MR.mat');
n_valid_modes = n_modes;

save(output_file, 'Phi', 'lambda', 'sigma', 'energy_pct', 'cum_energy', ...
     'n_valid_modes', 'time_steps', '-v7.3');
fprintf('POD results saved: %s\n', output_file);
