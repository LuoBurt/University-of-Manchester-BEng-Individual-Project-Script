%% =========================================================
%% Appendix A6 – Dynamic Mode Decomposition (DMD)
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Method: SVD-based DMD  (Schmid 2010; Tu et al. 2014)
%%
%% The snapshot matrix is split into two time-shifted matrices:
%%   X1 = X_full(:, 1:N_t-1)   [N_space x (N_t-1)]
%%   X2 = X_full(:, 2:N_t  )   [N_space x (N_t-1)]
%%
%% Economy SVD of X1:    X1 = U * S * V'    (rank-r truncation)
%% Reduced DMD operator: ~A = U' * X2 * V * S^{-1}  [r x r]
%% Eigendecomposition:   ~A * W = W * diag(lambda)
%% DMD modes:            Phi = U * W          [N_space x r]
%%
%% Continuous-time dynamics:
%%   lambda_c = log(lambda) / dt
%%   f = imag(lambda_c) / (2*pi)      frequency (Hz)
%%   sigma = real(lambda_c)           growth rate (s^-1)
%%
%% Three-condition filter retains physically relevant modes:
%%   Cond 1: |lambda| in [0.95, 1.05]   (near-neutral stability)
%%   Cond 2: f in [0.1, 250] Hz         (resolved frequency range)
%%   Cond 3: amplitude >= 10% of RMS    (energetically significant)
%%
%% Memory strategy: UtX2 = U' * X2 computed in spatial chunks
%% to avoid holding two copies of X_full in RAM simultaneously.
%%
%% Output: DMD_results_Ahmed_body_mean_removed.mat
%% =========================================================

clear; clc;

%% --- 1. Configuration ---
data_folder = 'E:\Individual Project\MATLAB data';
data_file   = fullfile(data_folder, 'X_global_MEAN_REMOVED_spatial_4x.mat');

% DMD parameters
r_trunc = 400;    % SVD truncation rank
dt      = 0.001; % time step (s)

% Ahmed body reference quantities
H_body = 0.072;   % m
U_ref  = 6.9;     % m/s

%% --- 2. Load snapshot matrix ---
fprintf('Loading data...\n');
matObj      = matfile(data_file);
info        = whos(matObj, 'X_global');
N_space     = info.size(1);
N_t         = info.size(2);
load(data_file, 'time_steps');

% Chunked read to avoid peak RAM usage
chunk_size = 1000;
n_chunks   = ceil(N_t / chunk_size);
X_full     = zeros(N_space, N_t);
for ci = 1:n_chunks
    c1 = (ci-1)*chunk_size + 1;
    c2 = min(ci*chunk_size, N_t);
    X_full(:, c1:c2) = matObj.X_global(:, c1:c2);
end
fprintf('Data loaded: [%d x %d]\n', N_space, N_t);

% Save first snapshot for amplitude calculation
x0 = X_full(:, 1);
m  = N_t - 1;   % number of snapshot pairs

%% --- 3. SVD of X1 = X_full(:, 1:end-1) ---
% Economy SVD via function handle avoids explicit memory copy of X1.
fprintf('Computing SVD (r = %d)...\n', r_trunc);
tic;
Afun = @(x, tflag) dmd_X1_matvec(X_full, x, tflag, m);
[U, S, V] = svds(Afun, [N_space, m], r_trunc);
fprintf('SVD complete in %.1f s\n', toc);

r = size(U, 2);   % actual truncation rank
singular_values = diag(S);
energy_cumsum = cumsum(singular_values.^2) / sum(singular_values.^2) * 100;
fprintf('r90 / r95 / r99 within r=%d: %d / %d / %d\n', r, ...
        find(energy_cumsum>=90,1), find(energy_cumsum>=95,1), find(energy_cumsum>=99,1));

%% --- 4. Build reduced DMD operator ---
% ~A = U' * X2 * V * S^{-1}   where X2 = X_full(:, 2:end)
% Computed in spatial chunks (peak usage ~1 GB/chunk) to avoid OOM.
fprintf('Computing U^T * X2 in spatial chunks...\n');
UtX2     = zeros(r, m);
sp_chunk = max(50, floor(1e9 / (N_t * 8)));
n_sp_ch  = ceil(N_space / sp_chunk);
for sc = 1:n_sp_ch
    sp1  = (sc-1)*sp_chunk + 1;
    sp2  = min(sc*sp_chunk, N_space);
    UtX2 = UtX2 + U(sp1:sp2, :)' * X_full(sp1:sp2, 2:end);
end
clear X_full;   % release after UtX2 is complete

Atilde = UtX2 * V / S;   % reduced operator [r x r]
clear UtX2 V;

%% --- 5. Eigendecomposition ---
fprintf('Eigendecomposition of Atilde...\n');
[W, Lambda] = eig(Atilde);
lambda      = diag(Lambda);          % discrete-time eigenvalues

% DMD spatial modes: Phi = U * W  [N_space x r]
Phi_DMD = U * W;
clear U W Lambda Atilde;

%% --- 6. Frequency and growth rate ---
lambda_c     = log(lambda) / dt;          % continuous-time eigenvalues
freq_dmd     = imag(lambda_c) / (2*pi);  % frequency (Hz)
growth_rate  = real(lambda_c);            % growth rate (s^-1)
St_H         = freq_dmd * H_body / U_ref; % Strouhal number (height)

%% --- 7. Mode energy and initial amplitude ---
% Solve x0 = Phi * b  (least-squares) then E_k = |b_k|^2 * ||Phi_k||^2
b_initial          = Phi_DMD \ double(x0);
mode_energy        = abs(b_initial).^2 .* vecnorm(Phi_DMD, 2, 1)'.^2;
mode_energy_norm   = mode_energy / sum(mode_energy);

%% --- 8. Three-condition filter ---
% Condition 1: near-neutral stability
lam_abs    = abs(lambda);
cond1_mask = (lam_abs >= 0.95) & (lam_abs <= 1.05);
fprintf('Cond 1 |lambda| in [0.95,1.05]: %d / %d modes\n', sum(cond1_mask), r);

% Condition 2: resolved frequency band
cond2_mask = cond1_mask & (abs(freq_dmd) >= 0.1) & (abs(freq_dmd) <= 250);
fprintf('Cond 2 f in [0.1,250] Hz:       %d modes\n', sum(cond2_mask));

% Condition 3: energetically significant (amplitude >= 10% of RMS)
amp_threshold = sqrt(mean(mode_energy)) * 0.1;
cond3_mask    = cond2_mask & (sqrt(mode_energy) >= amp_threshold);
n_valid       = sum(cond3_mask);
fprintf('Cond 3 amplitude >= %.2e:   %d modes retained\n', amp_threshold, n_valid);

% Sort retained modes by energy (descending)
valid_idx            = find(cond3_mask);
[~, vi_ord]          = sort(mode_energy(valid_idx), 'descend');
valid_idx_sorted     = valid_idx(vi_ord);

retained_energy_pct  = sum(mode_energy(cond3_mask)) / sum(mode_energy) * 100;
fprintf('Retained modes cover %.2f%% of total DMD energy\n', retained_energy_pct);

%% --- 9. Save results ---
dmd_results = struct( ...
    'Phi',                  Phi_DMD, ...
    'lambda',               lambda, ...
    'lambda_c',             lambda_c, ...
    'freq_dmd',             freq_dmd, ...
    'growth_rate',          growth_rate, ...
    'mode_energy',          mode_energy, ...
    'mode_energy_normalized', mode_energy_norm, ...
    'b_initial',            b_initial, ...
    'St_H',                 St_H, ...
    'dt',                   dt, ...
    'rank',                 r, ...
    'singular_values',      singular_values, ...
    'time_steps',           time_steps(1:end-1), ...
    'H_body',               H_body, ...
    'U_ref',                U_ref);

out_file = fullfile(data_folder, 'DMD_results_Ahmed_body_mean_removed.mat');
save(out_file, 'dmd_results', '-v7.3');
fprintf('DMD results saved: %s\n', out_file);

%% --- 10. Visualisation ---
figure('Position', [50 50 1600 900]);

% Panel 1: DMD energy spectrum with physical regions highlighted
subplot(2, 3, 1);
scatter(abs(St_H), mode_energy, 30, growth_rate, 'filled');
colormap(gca, jet);  colorbar;
hold on;
scatter(abs(St_H(cond3_mask)), mode_energy(cond3_mask), 80, lam_abs(cond3_mask), ...
        'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.8);
colormap(gca, parula);
xlabel('St_H');  ylabel('Mode Energy');
title('DMD Spectrum: St_H vs Energy');  grid on;  xlim([0 0.5]);

% Panel 2: eigenvalue unit circle
subplot(2, 3, 2);
theta = linspace(0, 2*pi, 300);
plot(cos(theta), sin(theta), 'r--', 'LineWidth', 2);
hold on;
scatter(real(lambda), imag(lambda), 20, mode_energy, 'filled');
colormap(gca, parula);
axis equal;  grid on;
xlabel('Re(\lambda)');  ylabel('Im(\lambda)');
title('Eigenvalue Unit Circle');

% Panel 3: growth rate vs St_H
subplot(2, 3, 3);
scatter(abs(St_H), growth_rate, 20, mode_energy, 'filled');
colormap(gca, jet);
hold on;
yline(0, 'r-', 'LineWidth', 2, 'Label', 'Neutral \sigma=0');
xlabel('St_H');  ylabel('Growth Rate \sigma (s^{-1})');
title('Growth Rate vs St_H');  grid on;  xlim([0 0.5]);

% Panel 4: cumulative energy
subplot(2, 3, 4);
sorted_e = sort(mode_energy, 'descend');
cum_e    = cumsum(sorted_e) / sum(mode_energy) * 100;
plot(1:length(cum_e), cum_e, 'b-', 'LineWidth', 2);
hold on;
yline(90, 'r--');  yline(99, 'g--');
xlabel('Number of Modes');  ylabel('Cumulative Energy (%)');
title('Cumulative Energy Distribution');  grid on;
xlim([1 min(50, length(cum_e))]);

% Panel 5: retained modes summary table
subplot(2, 3, 5);
axis off;
n_show  = min(n_valid, 8);
col_hdr = {'Rank', 'f (Hz)', 'St_H', '|lambda|', 'E (%)'};
tbl_dat = cell(n_show, 5);
for i = 1:n_show
    idx = valid_idx_sorted(i);
    tbl_dat(i,:) = {i, abs(freq_dmd(idx)), abs(St_H(idx)), ...
                    lam_abs(idx), mode_energy_norm(idx)*100};
end
uitable('Data', tbl_dat, 'ColumnName', col_hdr, ...
        'Units', 'normalized', 'Position', [0.68 0.07 0.30 0.40]);

sgtitle('DMD Analysis – Ahmed Body Wake (Mean-Removed Pressure)', ...
        'FontSize', 13, 'FontWeight', 'bold');

out_png = fullfile(data_folder, 'DMD_spectrum_analysis_mean_removed.png');
exportgraphics(gcf, out_png, 'Resolution', 300, 'BackgroundColor', 'white');
fprintf('Figure saved: %s\n', out_png);

%% =========================================================
%% Helper functions
%% =========================================================
function y = dmd_X1_matvec(X_full, x, tflag, n_cols)
% Matrix-vector product for A = X_full(:, 1:end-1) without explicit copy.
%   notransp: A*x  = X_full * [x; 0]
%   transp:   A'*x = (X_full'*x)(1:n_cols)
    if strcmp(tflag, 'notransp')
        y = X_full * [x(:); 0];
    else
        tmp = X_full' * x;
        y   = tmp(1:n_cols);
    end
end
