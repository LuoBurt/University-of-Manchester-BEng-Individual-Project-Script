%% =========================================================
%% Appendix A7 – DMD Stability and Rank Sensitivity Validation
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Validation tests (four figures):
%%
%%   Fig 1 – SVD singular-value energy decay
%%           Cumulative energy curve with r = 200 / 300 / 400 annotations.
%%           Confirms chosen truncation rank captures sufficient variance.
%%
%%   Fig 2 – Rank sensitivity: top-5 St_H stability across r = 200/300/400
%%           A flat curve across rank values shows the dominant frequencies
%%           are not artefacts of the truncation level.
%%
%%   Fig 3 – Eigenvalue unit circle  (r = 400 result)
%%           Near-neutral modes (|lambda| in [1-tol, 1+tol]) are coloured
%%           by energy; stable/unstable modes are shown in grey/red.
%%           Physically persistent structures cluster on the unit circle.
%%
%%   Fig 4 – Growth rate analysis  (r = 400 result)
%%           Scatter of sigma vs St_H; histogram of sigma;
%%           top-10 mode growth rates.  Near-zero sigma and |lambda|~1
%%           confirm quasi-periodic, non-transient coherent structures.
%%
%% Requires:
%%   DMD_results_Ahmed_body_mean_removed.mat   (from A6_DMD_Analysis.m)
%%   DMD_checkpoint_Xfull_mean_removed.mat     (or raw data file)
%%
%% Output: DMD_validation\   (png figures + Excel summary)
%% =========================================================

clear; clc;

%% --- 0. Configuration ---
data_folder   = 'E:\Individual Project\MATLAB data';
output_folder = fullfile(data_folder, 'DMD_validation');
if ~exist(output_folder, 'dir'), mkdir(output_folder); end

H_body = 0.072;    % m
U_ref  = 6.9;      % m/s
dt     = 0.001;    % s

rank_configs = [200, 300, 400];   % rank values to compare
tol_neutral  = 0.02;              % |lambda| within 1 +/- tol -> near-neutral

% Physical-band boundaries for integrated energy test
band_pump = struct('lo', 0.06, 'hi', 0.10, 'name', 'Pumping');
band_shed = struct('lo', 0.18, 'hi', 0.25, 'name', 'Shedding');

%% --- 1. Load r=400 DMD results ---
dmd_file = fullfile(data_folder, 'DMD_results_Ahmed_body_mean_removed.mat');
if ~isfile(dmd_file)
    error('Run A6_DMD_Analysis.m first to generate:\n  %s', dmd_file);
end
load(dmd_file, 'dmd_results');

lambda_r      = dmd_results.lambda;
freq_dmd_r    = dmd_results.freq_dmd;
growth_rate_r = dmd_results.growth_rate;
mode_energy_r = dmd_results.mode_energy;
St_H_r        = dmd_results.St_H;
r_loaded      = dmd_results.rank;
fprintf('Loaded DMD results: r = %d\n', r_loaded);

% Positive-frequency subset (remove conjugate duplicates)
pos_mask   = (freq_dmd_r >= 0);
lambda_pos = lambda_r(pos_mask);
growth_pos = growth_rate_r(pos_mask);
St_H_pos   = St_H_r(pos_mask);
energy_pos = mode_energy_r(pos_mask);

%% --- 2. Load snapshot data for rank sweep ---
checkpoint_file = fullfile(data_folder, 'DMD_checkpoint_Xfull_mean_removed.mat');
data_file_main  = fullfile(data_folder, 'X_global_MEAN_REMOVED_spatial_4x.mat');

if isfile(checkpoint_file)
    fprintf('Loading from checkpoint...\n');
    tic;
    load(checkpoint_file, 'X_full', 'n_spatial', 'n_snapshots');
    fprintf('Loaded in %.1f s\n', toc);
else
    fprintf('Loading from matfile (chunked)...\n');
    matObj      = matfile(data_file_main);
    info        = whos(matObj, 'X_global');
    n_spatial   = info.size(1);
    n_snapshots = info.size(2);
    chunk_t     = 1000;
    n_ct        = ceil(n_snapshots / chunk_t);
    X_full      = zeros(n_spatial, n_snapshots);
    tic;
    for ci = 1:n_ct
        c1 = (ci-1)*chunk_t + 1;
        c2 = min(ci*chunk_t, n_snapshots);
        X_full(:, c1:c2) = matObj.X_global(:, c1:c2);
    end
    fprintf('Loaded in %.1f s\n', toc);
end
x0 = double(X_full(:, 1));

%% --- 3. Gram-matrix snapshot SVD ---
% C_gram = X1' * X1  (accumulated in spatial chunks to avoid OOM)
% eig(C_gram) -> V_svd (right singular vectors of X1), sv_vals (singular values)
% This avoids the O(n_spatial * n_snapshots * r_max) cost of svds().
n_cols   = n_snapshots - 1;
r_max    = max(rank_configs);

gram_ckpt = fullfile(data_folder, 'DMD_val_gram_checkpoint.mat');
svd_ckpt  = fullfile(data_folder, 'DMD_val_svd_checkpoint.mat');

if isfile(gram_ckpt)
    fprintf('Loading gram checkpoint...\n');
    load(gram_ckpt, 'C_gram', 'D_cross', 'x1_proj');
    clear X_full;
else
    sp_chunk = max(50, floor(1e9 / (n_snapshots * 8)));
    n_sp_ch  = ceil(n_spatial / sp_chunk);
    C_gram   = zeros(n_cols, n_cols);
    D_cross  = zeros(n_cols, n_cols);
    x1_proj  = zeros(n_cols, 1);
    fprintf('Building C_gram + D_cross (%d spatial chunks)...\n', n_sp_ch);
    tic;
    for sc = 1:n_sp_ch
        sp1 = (sc-1)*sp_chunk + 1;
        sp2 = min(sc*sp_chunk, n_spatial);
        X1c = X_full(sp1:sp2, 1:end-1);
        X2c = X_full(sp1:sp2, 2:end);
        C_gram  = C_gram  + X1c' * X1c;
        D_cross = D_cross + X1c' * X2c;
        x1_proj = x1_proj + X1c' * x0(sp1:sp2);
    end
    fprintf('Gram matrices built in %.1f s\n', toc);
    clear X_full;
    save(gram_ckpt, 'C_gram', 'D_cross', 'x1_proj', '-v7.3');
end

if isfile(svd_ckpt)
    load(svd_ckpt, 'V_svd', 'sv_vals', 'sv_cum');
    if length(sv_vals) < r_max
        fprintf('SVD checkpoint has fewer than r_max=%d modes; recomputing.\n', r_max);
        delete(svd_ckpt);
    end
end

if ~exist('V_svd', 'var')
    fprintf('Running eig(C_gram) [%d x %d]...\n', n_cols, n_cols);
    tic;
    [V_eig, sv_sq] = eig(C_gram, 'vector');
    [sv_sq_s, si]  = sort(sv_sq, 'descend');
    V_svd   = V_eig(:, si(1:r_max));
    sv_vals = sqrt(max(sv_sq_s(1:r_max), 0));
    sv_cum  = cumsum(sv_vals.^2) / sum(sv_sq_s) * 100;
    fprintf('eig complete in %.1f s\n', toc);
    save(svd_ckpt, 'V_svd', 'sv_vals', 'sv_cum', '-v7.3');
    clear V_eig;
end
clear C_gram;

% Precompute projections (used in rank sweep parfor)
Vt_D  = V_svd' * D_cross;   % [r_max x n_cols]
Vt_x1 = V_svd' * x1_proj;  % [r_max x 1]
clear D_cross x1_proj;

%% --- 4. Fig 1: SVD singular-value energy decay ---
n_ranks_all = length(rank_configs);
figure('Units', 'centimeters', 'Position', [2 2 28 12], 'Color', 'white');

subplot(1, 2, 1);
semilogy(1:r_max, sv_vals, 'b-', 'LineWidth', 1.5);
hold on;
col_r = {'r', [0.85 0.45 0], [0.2 0.6 0.2]};
for mi = 1:n_ranks_all
    m = rank_configs(mi);
    semilogy(m, sv_vals(m), 'o', 'MarkerSize', 10, 'LineWidth', 2.2, ...
             'Color', col_r{mi}, 'MarkerFaceColor', col_r{mi});
    text(m + r_max*0.02, sv_vals(m), sprintf('  r=%d', m), ...
         'FontSize', 9, 'Color', col_r{mi}, 'FontWeight', 'bold');
end
xlabel('Mode index');  ylabel('Singular value \sigma_i');
title('Singular Value Spectrum', 'FontWeight', 'bold');
xlim([1 r_max]);  grid on;

subplot(1, 2, 2);
plot(1:r_max, sv_cum, 'b-', 'LineWidth', 2);
hold on;
yline(90, 'k:', 'LineWidth', 1.2);
yline(95, 'k--', 'LineWidth', 1.2);
yline(99, 'k-',  'LineWidth', 1.0);
for mi = 1:n_ranks_all
    m   = rank_configs(mi);
    e_m = sv_cum(m);
    plot([m m], [0 e_m], '--', 'Color', col_r{mi}, 'LineWidth', 1.0, ...
         'HandleVisibility', 'off');
    plot([0 m], [e_m e_m], '--', 'Color', col_r{mi}, 'LineWidth', 1.0, ...
         'HandleVisibility', 'off');
    plot(m, e_m, 'o', 'MarkerSize', 10, 'LineWidth', 2.2, ...
         'Color', col_r{mi}, 'MarkerFaceColor', col_r{mi}, 'HandleVisibility', 'off');
    text(m + r_max*0.02, e_m + 1.5, sprintf('r=%d: %.1f%%', m, e_m), ...
         'FontSize', 9, 'Color', col_r{mi}, 'FontWeight', 'bold');
end
xlabel('Number of modes (rank r)');  ylabel('Cumulative Energy (%)');
title('Cumulative SVD Energy', 'FontWeight', 'bold');
xlim([0 r_max+5]);  ylim([0 102]);  grid on;

sgtitle(sprintf('SVD Singular Value Energy Decay  (r_{max} = %d)', r_max), ...
        'FontSize', 13, 'FontWeight', 'bold');
exportgraphics(gcf, fullfile(output_folder, 'DMD_val_svd_energy.png'), ...
               'Resolution', 300, 'BackgroundColor', 'white');

%% --- 5. Rank sensitivity sweep ---
n_ranks = n_ranks_all;
rank_results_cell = cell(n_ranks, 1);

parfor ri = 1:n_ranks
    r    = rank_configs(ri);
    Vr   = V_svd(:, 1:r);
    sv_r = sv_vals(1:r);

    % Reduced DMD operator (snapshot method)
    UtX2_r = Vt_D(1:r, :) ./ sv_r(:);
    Atilde  = (UtX2_r * Vr) ./ sv_r(:)';

    [W_eig, Lam_eig] = eig(Atilde);
    lam_r   = diag(Lam_eig);
    lam_c_r = log(lam_r) / dt;
    freq_r  = imag(lam_c_r) / (2*pi);
    gr_r    = real(lam_c_r);
    St_H_ri = freq_r * H_body / U_ref;

    % Mode energy (b = W\(Ur'*x0), ||Phi||^2 = ||W_j||^2)
    Ur_T_x0      = Vt_x1(1:r) ./ sv_r(:);
    b_r          = W_eig \ Ur_T_x0;
    phi_norm_sq  = sum(abs(W_eig).^2, 1)';
    mode_energy_ri = abs(b_r).^2 .* phi_norm_sq;

    % Positive-frequency subset
    pmask          = (freq_r >= 0);
    St_H_pos_r     = abs(St_H_ri(pmask));
    energy_pos_r   = mode_energy_ri(pmask);
    gr_pos_r       = gr_r(pmask);
    total_e        = sum(energy_pos_r);

    % Physical-band energies
    pump_e = sum(energy_pos_r(St_H_pos_r>=0.06 & St_H_pos_r<=0.10)) / total_e * 100;
    shed_e = sum(energy_pos_r(St_H_pos_r>=0.18 & St_H_pos_r<=0.25)) / total_e * 100;

    % Top-5 dominant modes by energy
    [~, top_i] = sort(energy_pos_r, 'descend');
    n_top      = min(5, length(top_i));

    s              = struct();
    s.r            = r;
    s.pump_e_pct   = pump_e;
    s.shed_e_pct   = shed_e;
    s.top_St_H     = St_H_pos_r(top_i(1:n_top));
    s.top_energy   = energy_pos_r(top_i(1:n_top)) / total_e * 100;
    s.top_growth   = gr_pos_r(top_i(1:n_top));
    rank_results_cell{ri} = s;
end
rank_results = [rank_results_cell{:}];
clear Vt_D Vt_x1 V_svd;

%% --- 6. Fig 2: Rank sensitivity – top-5 St_H traces ---
figure('Units', 'centimeters', 'Position', [2 2 36 20], 'Color', 'white');
colors5 = lines(5);

for k = 1:5
    subplot(2, 3, k);
    st_k = NaN(1, n_ranks);
    for ri = 1:n_ranks
        if k <= length(rank_results(ri).top_St_H)
            st_k(ri) = rank_results(ri).top_St_H(k);
        end
    end
    plot(rank_configs, st_k, '-o', 'LineWidth', 2.5, 'MarkerSize', 9, ...
         'Color', colors5(k,:), 'MarkerFaceColor', colors5(k,:));
    hold on;
    % Annotate relative variation
    valid_k = st_k(~isnan(st_k) & st_k > 0);
    if length(valid_k) > 1
        delta_pct = (max(valid_k)-min(valid_k)) / mean(valid_k) * 100;
        text(rank_configs(end), max(valid_k)*1.05, sprintf('\\Delta=%.1f%%', delta_pct), ...
             'FontSize', 9, 'Color', colors5(k,:), 'FontWeight', 'bold', ...
             'HorizontalAlignment', 'right');
    end
    for ri = 1:n_ranks
        if ~isnan(st_k(ri))
            text(rank_configs(ri), st_k(ri)-0.005, sprintf('%.4f', st_k(ri)), ...
                 'FontSize', 8, 'HorizontalAlignment', 'center', 'Color', colors5(k,:));
        end
    end
    yline(0.08, 'k:', 'LineWidth', 1);  % pumping reference
    yline(0.20, 'b:', 'LineWidth', 1);  % shedding reference
    xlabel('Truncation Rank  r');  ylabel('St_H');
    title(sprintf('Mode %d dominant St_H', k), 'FontWeight', 'bold');
    xticks(rank_configs);  grid on;
end

% Panel 6: physical-band energy comparison
subplot(2, 3, 6);
pump_e_vals = arrayfun(@(s) s.pump_e_pct, rank_results);
shed_e_vals = arrayfun(@(s) s.shed_e_pct, rank_results);
plot(rank_configs, pump_e_vals, 'g-o', 'LineWidth', 2.5, 'MarkerSize', 9, ...
     'MarkerFaceColor', 'g', 'DisplayName', 'Pumping St_H [0.06-0.10]');
hold on;
plot(rank_configs, shed_e_vals, 'b-s', 'LineWidth', 2.5, 'MarkerSize', 9, ...
     'MarkerFaceColor', 'b', 'DisplayName', 'Shedding St_H [0.18-0.25]');
xlabel('Truncation Rank  r');  ylabel('Band Energy (% of total)');
title('Physical-Band Integrated Energy', 'FontWeight', 'bold');
legend('Location', 'best');  xticks(rank_configs);  grid on;

sgtitle('DMD Rank Sensitivity – Top-5 St_H Stability', ...
        'FontSize', 13, 'FontWeight', 'bold');
exportgraphics(gcf, fullfile(output_folder, 'DMD_val_rank_sensitivity.png'), ...
               'Resolution', 300, 'BackgroundColor', 'white');

%% --- 7. Fig 3: Eigenvalue unit circle ---
lam_abs_all   = abs(lambda_r);
near_neutral  = abs(lam_abs_all - 1) <= tol_neutral;
unstable_mask = lam_abs_all > 1 + tol_neutral;
stable_mask   = lam_abs_all < 1 - tol_neutral;
e_norm_all    = mode_energy_r / sum(mode_energy_r);

figure('Units', 'centimeters', 'Position', [2 2 20 20], 'Color', 'white');

theta_circ = linspace(0, 2*pi, 600);
plot(cos(theta_circ), sin(theta_circ), 'k-', 'LineWidth', 2.2, 'HandleVisibility', 'off');
hold on;
plot((1-tol_neutral)*cos(theta_circ), (1-tol_neutral)*sin(theta_circ), ...
     'k--', 'LineWidth', 0.8, 'HandleVisibility', 'off');
plot((1+tol_neutral)*cos(theta_circ), (1+tol_neutral)*sin(theta_circ), ...
     'k--', 'LineWidth', 0.8, 'HandleVisibility', 'off');

% Stable modes (grey)
if any(stable_mask)
    scatter(real(lambda_r(stable_mask)), imag(lambda_r(stable_mask)), ...
            15, [0.70 0.70 0.70], 'filled', 'MarkerFaceAlpha', 0.4, ...
            'HandleVisibility', 'off');
end
% Unstable modes (red)
if any(unstable_mask)
    scatter(real(lambda_r(unstable_mask)), imag(lambda_r(unstable_mask)), ...
            60, [0.88 0.12 0.12], 'filled', 'MarkerFaceAlpha', 0.8, ...
            'HandleVisibility', 'off');
end
% Near-neutral modes coloured by energy
if any(near_neutral)
    sz_nn = 30 + e_norm_all(near_neutral) / max(e_norm_all) * 300;
    scatter(real(lambda_r(near_neutral)), imag(lambda_r(near_neutral)), ...
            sz_nn, e_norm_all(near_neutral), 'filled', 'HandleVisibility', 'off');
end
colormap(gca, parula);
cb = colorbar('Location', 'eastoutside');
cb.Label.String   = 'Norm. mode energy  (near-neutral only)';
cb.Label.FontSize = 9;

% Label near-neutral positive-frequency modes by St_H
nn_pos   = near_neutral & pos_mask;
lam_nn   = lambda_r(nn_pos);
st_nn    = abs(real(St_H_r(nn_pos)));
e_nn     = mode_energy_r(nn_pos);
[~, ord] = sort(e_nn, 'descend');
for k = 1:length(ord)
    lam_k = lam_nn(ord(k));
    st_k  = st_nn(ord(k));
    plot(real(lam_k), imag(lam_k), 'ko', 'MarkerSize', 12, 'LineWidth', 1.8, ...
         'HandleVisibility', 'off');
    x_off = 0.04 * sign(real(lam_k) - 0.5 + eps);
    text(real(lam_k)+x_off, imag(lam_k)+0.04, sprintf('St_H=%.3f', st_k), ...
         'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.55]);
    if abs(imag(lam_k)) > 1e-6
        plot(real(lam_k), -imag(lam_k), 'ko', 'MarkerSize', 12, 'LineWidth', 1.8, ...
             'HandleVisibility', 'off');
        text(real(lam_k)+x_off, -imag(lam_k)-0.08, sprintf('St_H=%.3f', st_k), ...
             'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.55]);
    end
end

stats_str = sprintf(['Near-neutral: %d (%.0f%%)\n' ...
                     'Stable:       %d (%.0f%%)\n' ...
                     'Unstable:     %d (%.0f%%)'], ...
    sum(near_neutral), sum(near_neutral)/r_loaded*100, ...
    sum(stable_mask),  sum(stable_mask) /r_loaded*100, ...
    sum(unstable_mask),sum(unstable_mask)/r_loaded*100);
ax_c = gca;
text(ax_c.XLim(1)+0.05, ax_c.YLim(2)-0.05, stats_str, ...
     'FontSize', 9, 'VerticalAlignment', 'top', ...
     'BackgroundColor', [0.96 0.96 0.96], 'EdgeColor', [0.4 0.4 0.4]);

axis equal;  xlim([-1.6 1.6]);  ylim([-1.6 1.6]);
xlabel('Re(\lambda)', 'FontSize', 12);  ylabel('Im(\lambda)', 'FontSize', 12);
title(sprintf('DMD Eigenvalue Unit Circle  (r = %d)', r_loaded), ...
      'FontSize', 12, 'FontWeight', 'bold');
grid on;

exportgraphics(gcf, fullfile(output_folder, 'DMD_val_eigenvalue_unit_circle.png'), ...
               'Resolution', 300, 'BackgroundColor', 'white');

%% --- 8. Fig 4: Growth rate analysis ---
St_lo = 0.01;  St_hi = 0.60;
phys_mask  = abs(St_H_pos) >= St_lo & abs(St_H_pos) <= St_hi;
St_H_phys  = abs(St_H_pos(phys_mask));
gr_phys    = real(growth_pos(phys_mask));
e_phys     = energy_pos(phys_mask) / sum(energy_pos);

[~, top10_i] = sort(energy_pos, 'descend');
n_top10 = min(10, length(top10_i));
top10_StH = abs(St_H_pos(top10_i(1:n_top10)));
top10_gr  = real(growth_pos(top10_i(1:n_top10)));
top10_ep  = energy_pos(top10_i(1:n_top10)) / sum(energy_pos) * 100;

figure('Units', 'centimeters', 'Position', [2 2 32 24], 'Color', 'white');

% Panel 1: growth rate vs St_H
subplot(2, 2, 1);
scatter(St_H_phys, gr_phys, 20 + e_phys/max(e_phys)*300, e_phys, 'filled');
colormap(gca, jet);  colorbar;
hold on;
yline(0, 'k-', 'LineWidth', 2.2);
ylims1 = ylim;
patch([0.06 0.10 0.10 0.06], [ylims1(1) ylims1(1) ylims1(2) ylims1(2)], ...
      [0.8 1 0.8], 'FaceAlpha', 0.18, 'EdgeColor', 'none', 'HandleVisibility', 'off');
patch([0.17 0.27 0.27 0.17], [ylims1(1) ylims1(1) ylims1(2) ylims1(2)], ...
      [0.8 0.8 1], 'FaceAlpha', 0.18, 'EdgeColor', 'none', 'HandleVisibility', 'off');
text(0.08, ylims1(2)*0.88, 'Pumping',  'FontSize', 9, 'Color', [0 0.5 0], 'FontWeight', 'bold');
text(0.20, ylims1(2)*0.88, 'Shedding', 'FontSize', 9, 'Color', [0 0 0.8], 'FontWeight', 'bold');
xlabel('St_H');  ylabel('Growth Rate \sigma (s^{-1})');
title('Growth Rate vs St_H  (marker size ~ energy)', 'FontWeight', 'bold');
xlim([0 St_hi]);  grid on;

% Panel 2: |lambda| - 1 vs St_H
subplot(2, 2, 2);
lam_phys = abs(lambda_pos(phys_mask));
scatter(St_H_phys, lam_phys - 1, 20 + e_phys/max(e_phys)*300, e_phys, 'filled');
colormap(gca, jet);  colorbar;
hold on;
yline(0,             'k-',  'LineWidth', 2.2);
yline( tol_neutral,  'k--', 'LineWidth', 1.2, 'DisplayName', '+tol');
yline(-tol_neutral,  'k--', 'LineWidth', 1.2, 'HandleVisibility', 'off');
xlabel('St_H');  ylabel('|\lambda| - 1');
title('Deviation from Unit Circle', 'FontWeight', 'bold');
legend('Location', 'northeast');  xlim([0 St_hi]);  grid on;

% Panel 3: growth rate histogram
subplot(2, 2, 3);
histogram(real(growth_pos), 50, 'FaceColor', [0.25 0.50 0.82], 'EdgeColor', 'white');
hold on;
xline(0, 'r-', 'LineWidth', 2.5, 'DisplayName', '\sigma = 0');
xline(mean(real(growth_pos)), 'g--', 'LineWidth', 2.0, ...
      'DisplayName', sprintf('Mean = %.2e', mean(real(growth_pos))));
xline(median(real(growth_pos)), 'm-.', 'LineWidth', 1.8, ...
      'DisplayName', sprintf('Median = %.2e', median(real(growth_pos))));
xlabel('Growth Rate \sigma (s^{-1})');  ylabel('Number of modes');
title('Growth Rate Distribution  (all positive-frequency modes)', 'FontWeight', 'bold');
legend('Location', 'best');  grid on;

% Panel 4: top-10 mode growth rate bars
subplot(2, 2, 4);
for k = 1:n_top10
    fc = [0.35 0.60 0.92];
    if top10_gr(k) > 0, fc = [0.88 0.25 0.25]; end
    barh(k, top10_gr(k), 0.6, 'FaceColor', fc, 'EdgeColor', 'white');
    hold on;
end
xline(0, 'k-', 'LineWidth', 2.2);
x_rng = max(abs(top10_gr));
if x_rng == 0, x_rng = 1; end
for k = 1:n_top10
    ha = 'left';  x_lbl = top10_gr(k) + x_rng*0.03;
    if top10_gr(k) < 0, ha = 'right'; x_lbl = top10_gr(k) - x_rng*0.03; end
    text(x_lbl, k, sprintf('  St_H=%.3f  (%.1f%%)', top10_StH(k), top10_ep(k)), ...
         'FontSize', 8.5, 'VerticalAlignment', 'middle', 'HorizontalAlignment', ha, ...
         'FontWeight', 'bold');
end
set(gca, 'YDir', 'reverse');
yticks(1:n_top10);
yticklabels(arrayfun(@(k) sprintf('Mode %d', k), 1:n_top10, 'UniformOutput', false));
xlabel('Growth Rate \sigma (s^{-1})');
title({'Top-10 Mode Growth Rates', 'Blue = stable/neutral | Red = growing'}, ...
      'FontWeight', 'bold');
xlim([-x_rng*1.5, x_rng*1.5]);  grid on;

sgtitle({'DMD Growth Rate and Stability Analysis', ...
         'Near-zero \sigma and |\lambda|~1 confirm quasi-periodic, non-transient structures'}, ...
        'FontSize', 13, 'FontWeight', 'bold');
exportgraphics(gcf, fullfile(output_folder, 'DMD_val_growth_rate.png'), ...
               'Resolution', 300, 'BackgroundColor', 'white');

%% --- 9. Console summary ---
fprintf('\nDMD Validation Summary\n');
fprintf('================================================\n');
r90_sv = find(sv_cum >= 90, 1);  if isempty(r90_sv), r90_sv = r_max; end
r95_sv = find(sv_cum >= 95, 1);  if isempty(r95_sv), r95_sv = r_max; end
r99_sv = find(sv_cum >= 99, 1);  if isempty(r99_sv), r99_sv = r_max; end
fprintf('SVD energy thresholds (r_max=%d): r90=%d  r95=%d  r99=%d\n', ...
        r_max, r90_sv, r95_sv, r99_sv);

fprintf('\nRank sensitivity:\n');
fprintf('  %-8s %-12s %-12s\n', 'Rank r', 'Pump E(%)', 'Shed E(%)');
fprintf('  %s\n', repmat('-', 1, 36));
for ri = 1:n_ranks
    fprintf('  %-8d %-12.3f %-12.3f\n', rank_results(ri).r, ...
            rank_results(ri).pump_e_pct, rank_results(ri).shed_e_pct);
end

fprintf('\nEigenvalue stability (r=%d):\n', r_loaded);
fprintf('  Near-neutral |lambda| in [%.2f,%.2f]: %d modes (%.0f%%)\n', ...
        1-tol_neutral, 1+tol_neutral, sum(near_neutral), sum(near_neutral)/r_loaded*100);
fprintf('  Stable  |lambda| < %.2f: %d modes (%.0f%%)\n', ...
        1-tol_neutral, sum(stable_mask), sum(stable_mask)/r_loaded*100);
fprintf('  Unstable|lambda| > %.2f: %d modes (%.0f%%)\n', ...
        1+tol_neutral, sum(unstable_mask), sum(unstable_mask)/r_loaded*100);

fprintf('\nOutput folder: %s\n', output_folder);
fprintf('Figures saved:\n');
fprintf('  DMD_val_svd_energy.png\n');
fprintf('  DMD_val_rank_sensitivity.png\n');
fprintf('  DMD_val_eigenvalue_unit_circle.png\n');
fprintf('  DMD_val_growth_rate.png\n');
