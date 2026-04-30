%% =========================================================
%% Appendix A5 – SPOD Mode Orthogonality Check
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Verifies that the top-5 SPOD spatial modes at each of the
%% 8 target Strouhal numbers satisfy the Hermitian orthonormality
%% condition:
%%
%%   G = Phi^H * Phi = I_5
%%
%% SPOD modes are complex; the inner product is therefore Hermitian:
%%   G_ij = < Phi_i, Phi_j > = Phi_i^H * Phi_j
%%
%% Correct CSD and normalisation (see Appendix A4):
%%   C_f  = Q_f^H * Q_f / n_used_blocks    (Hermitian PSD matrix)
%%   Phi_k = Q_f * v_k / sqrt(n_used_blocks * lambda_k)
%%
%% Output: SPOD_orthogonality_check.png  (2x4 subplot figure)
%% =========================================================

clear; clc;

%% --- 1. Recompute SPOD modes at target St_H values ---
% (same parameters as A4_SPOD_Analysis.m)
data_folder = 'E:\Individual Project\MATLAB data';
data_file   = fullfile(data_folder, 'X_global_MEAN_REMOVED_spatial_4x.mat');
load(data_file, 'X_global','time_steps');

N_space = size(X_global,1);
N_t     = size(X_global,2);
dt      = (time_steps(end)-time_steps(1))/(N_t-1);
fs      = 1/dt;
nDFT    = 512;   nOverlap = nDFT/2;   window = hamming(nDFT);
H_char  = 0.072; U_ref    = 6.9;

nBlocks = floor((N_t-nOverlap)/(nDFT-nOverlap));
nFreq   = floor(nDFT/2)+1;
freq    = (0:nFreq-1)*fs/nDFT;

% Target Strouhal numbers and corresponding frequency bins
target_St_H   = [0, 0.041, 0.082, 0.102, 0.204, 0.245, 0.51, 0.999];
target_Hz     = target_St_H * U_ref / H_char;
n_targets     = length(target_St_H);
n_modes_check = 5;   % modes to verify per frequency

Phi_stored = cell(n_targets, 1);    % stores [N_space x n_modes_check] per target

for ti = 1:n_targets
    % Map target St_H to nearest frequency bin
    [~, bin_idx] = min(abs(freq - target_Hz(ti)));

    % Build Q_f: DFT coefficient matrix [N_space x n_used_blocks]
    Q_f = zeros(N_space, nBlocks);
    n_used = 0;
    for b = 1:nBlocks
        i1 = (b-1)*(nDFT-nOverlap)+1;  i2 = i1+nDFT-1;
        if i2 > N_t, break; end
        qfft     = fft(X_global(:,i1:i2).*window', nDFT, 2);
        Q_f(:,b) = qfft(:,bin_idx);
        n_used   = n_used + 1;
    end
    Q_f = Q_f(:, 1:n_used);

    % Hermitian CSD and eigendecomposition
    C_f           = (Q_f' * Q_f) / n_used;
    [V_r, D_r]    = eig(C_f);
    [lam, si_ord] = sort(real(diag(D_r)), 'descend');
    V_r = V_r(:, si_ord);   lam = max(lam, 0);

    % Normalise modes: Phi = Q_f * v / sqrt(n_used * lambda)
    n_orth   = min(n_modes_check, n_used);
    Phi_orth = Q_f * V_r(:, 1:n_orth);
    for k = 1:n_orth
        nrm = sqrt(n_used * lam(k));
        if nrm > 1e-12, Phi_orth(:,k) = Phi_orth(:,k)/nrm; end
    end
    Phi_stored{ti} = Phi_orth;
end

%% --- 2. Compute and visualise Gram matrices ---
% Compute G = Phi^H * Phi for each target frequency
% White-to-navy single-hue colormap (magnitude of inner product)
n_col = 256;
cmap_wn = [linspace(1,0,n_col)', linspace(1,0.12,n_col)', linspace(1,0.48,n_col)'];

fig = figure('Units','centimeters','Position',[2 2 36 20],'Color','white');

for ti = 1:n_targets
    Phi = Phi_stored{ti};
    G   = Phi' * Phi;     % Hermitian inner product [n_modes x n_modes]
    G_abs = abs(G);       % magnitude for display

    % Error metrics for this frequency
    nc       = size(G,1);
    diag_dev = max(abs(diag(G_abs)-1));
    off_mask = ~logical(eye(nc));
    max_off  = max(abs(G_abs(off_mask)));

    ax = subplot(2, 4, ti);
    imagesc(G_abs);
    colormap(ax, cmap_wn);  clim([0 1]);
    axis square;

    % Draw red border if any off-diagonal |G_ij| > 0.01
    if max_off > 0.01
        pos = get(ax,'Position');
        annotation('rectangle',[pos(1),pos(2),pos(3),pos(4)], ...
                   'Color',[0.85 0.10 0.10],'LineWidth',2);
    end

    St_actual = freq(round((target_Hz(ti)/(fs/nDFT)))+1) * H_char / U_ref;
    title(ax, sprintf('St_H = %.3f', St_actual), ...
          'FontSize',10,'FontWeight','bold');
    xlabel(ax,'Mode j','FontSize',9);
    ylabel(ax,'Mode i','FontSize',9);
    set(ax,'XTick',1:nc,'YTick',1:nc,'FontSize',8);

    % Annotate diagonal values
    for k = 1:nc
        text(ax, k, k, sprintf('%.2f',G_abs(k,k)), ...
             'HorizontalAlignment','center','FontSize',7,'Color','white','FontWeight','bold');
    end

    % Annotate max off-diagonal
    text(ax, 0.5, nc+0.6, sprintf('max off = %.2e',max_off), ...
         'FontSize',7,'Color',[0.6 0 0],'Units','data');
end

cb = colorbar('Position',[0.93 0.15 0.015 0.70]);
cb.Label.String   = '|G_{ij}| = |\langle\Phi_i, \Phi_j\rangle|';
cb.Label.FontSize = 10;

sgtitle('SPOD Mode Orthogonality Check: |G_{ij}| = |\Phi^H \Phi|  (target: I_5)', ...
        'FontSize',13,'FontWeight','bold');

%% --- 3. Export ---
out_png = fullfile(data_folder,'SPOD_orthogonality_check.png');
exportgraphics(fig, out_png,'Resolution',300,'BackgroundColor','white');
fprintf('Figure saved: %s\n', out_png);
