%% =========================================================
%% Appendix A3 – POD Orthonormality Check
%% Ahmed Body Wake – Mean-Removed Pressure Field
%% =========================================================
%% Verifies that the saved POD spatial modes satisfy:
%%
%%   G = Phi^T * Phi = I_n      (identity matrix)
%%
%% which requires simultaneously:
%%   Condition A (unit norm):     G_ii  = 1   for all i
%%   Condition B (orthogonality): G_ij  = 0   for i ~= j
%%
%% Both conditions arise from the SVD guarantee U^T U = I.
%% Numerical deviations quantify the effect of single-precision
%% storage and data-pipeline operations on the basis quality.
%%
%% Output: POD_orthonormality_check.png  (300 dpi, dissertation quality)
%% =========================================================

clear; clc;

%% --- 1. Load POD modes ---
data_folder = 'E:\Individual Project\MATLAB data';
pod_file    = fullfile(data_folder, 'POD_frequency_analysis_MR.mat');
n_check     = 20;   % number of modes included in Gram matrix

load(pod_file, 'Phi', 'lambda');
N_space = size(Phi, 1);
n_modes = size(Phi, 2);
n_check = min(n_check, n_modes);

% Ensure double precision for accurate inner-product computation
Phi_check    = double(Phi(:, 1:n_check));
energy_pct   = lambda(1:n_check) / sum(lambda) * 100;
cum_energy   = cumsum(energy_pct);

fprintf('Checking orthonormality of first %d POD modes.\n', n_check);
fprintf('Cumulative energy covered: %.2f%%\n\n', cum_energy(end));

%% --- 2. Gram matrix G = Phi^T * Phi ---
G = Phi_check' * Phi_check;   % [n_check x n_check], should equal I

%% --- 3. Error metrics ---
% Condition A: diagonal deviation from 1  (unit norm)
diag_err  = abs(diag(G) - 1);
max_A     = max(diag_err);
rms_A     = sqrt(mean(diag_err.^2));

% Condition B: off-diagonal magnitude  (orthogonality)
mask_off  = ~logical(eye(n_check));
off_vals  = G(mask_off);
max_B     = max(abs(off_vals));
rms_B     = sqrt(mean(off_vals.^2));

fprintf('Condition A – unit norm    (G_ii = 1):\n');
fprintf('  max |G_ii - 1| = %.4e\n', max_A);
fprintf('  RMS |G_ii - 1| = %.4e\n\n', rms_A);
fprintf('Condition B – orthogonality (G_ij = 0, i~=j):\n');
fprintf('  max |G_ij|     = %.4e\n', max_B);
fprintf('  RMS |G_ij|     = %.4e\n\n', rms_B);

%% --- 4. Dissertation-quality figure ---
% Diverging blue-white-red colormap (blue = negative, white = zero, red = positive)
nc   = 512; h = nc/2;
cmap = [[linspace(0.08,1,h)', linspace(0.30,1,h)', linspace(0.78,1,h)']; ...
        [linspace(1,0.78,h)', linspace(1,0.08,h)', linspace(1,0.08,h)']];

fig = figure('Units','centimeters','Position',[2 2 28 16],'Color','white');

% Panel 1: Gram matrix heatmap
ax1 = axes('Position',[0.07 0.14 0.52 0.68]);
clim_val = max(1e-12, min(0.1, max_B * 20));
imagesc(ax1, G);
colormap(ax1, cmap);  clim(ax1, [-clim_val, clim_val]);
hold(ax1,'on');

% Overprint diagonal entries in green with actual value
for k = 1:n_check
    rectangle(ax1,'Position',[k-0.5,k-0.5,1,1],'FaceColor',[0.12 0.62 0.12],'EdgeColor','none');
    text(ax1, k, k, sprintf('%.5f', G(k,k)), 'HorizontalAlignment','center', ...
         'FontSize',6.0,'FontWeight','bold','Color','white');
end

% Mark largest off-diagonal element with black border
[~, idx_max] = max(abs(off_vals));
tmp = find(mask_off);
[rm, cm] = ind2sub([n_check,n_check], tmp(idx_max));
rectangle(ax1,'Position',[cm-0.5,rm-0.5,1,1],'EdgeColor','k','LineWidth',1.8,'FaceColor','none');

cb1 = colorbar(ax1,'Location','eastoutside');
cb1.Label.String = '\langle\Phi_i, \Phi_j\rangle  (off-diagonal scale)';
cb1.Label.FontSize = 9;
axis(ax1,'equal','tight');
set(ax1,'XTick',1:n_check,'YTick',1:n_check,'FontSize',8,'TickDir','out');
xlabel(ax1,'Mode index  j','FontSize',11,'FontWeight','bold');
ylabel(ax1,'Mode index  i','FontSize',11,'FontWeight','bold');
title(ax1, sprintf('Gram Matrix  G = \\Phi^T\\Phi  (first %d modes)', n_check), ...
      'FontSize',12,'FontWeight','bold');

% Panel 2: per-mode norm bar chart
ax2 = axes('Position',[0.69 0.55 0.28 0.28]);
bar(ax2, 1:n_check, diag(G), 0.7, 'FaceColor',[0.20 0.55 0.82],'EdgeColor','white');
hold(ax2,'on');
yline(ax2, 1.0,'k--','LineWidth',1.5);
ylim(ax2, [max(0.99, min(diag(G))-0.002),  min(1.01, max(diag(G))+0.002)]);
set(ax2,'FontSize',8,'TickDir','out'); grid(ax2,'on');
xlabel(ax2,'Mode  i','FontSize',9,'FontWeight','bold');
ylabel(ax2,'G_{ii} = ||\Phi_i||^2','FontSize',9,'FontWeight','bold');
title(ax2,'Condition A: unit norm (G_{ii} = 1)','FontSize',9.5,'FontWeight','bold');

% Panel 3: individual energy and cumulative energy
ax3 = axes('Position',[0.69 0.14 0.28 0.28]);
bar(ax3, 1:n_check, energy_pct, 0.7, 'FaceColor',[0.30 0.65 0.35],'EdgeColor','white');
hold(ax3,'on');
yyaxis(ax3,'right');
plot(ax3, 1:n_check, cum_energy,'r-o','LineWidth',1.5,'MarkerSize',4);
yline(ax3, 90,'r--','LineWidth',1.0);
ylabel(ax3,'Cumulative energy (%)','FontSize',9,'FontWeight','bold','Color',[0.70 0.10 0.10]);
ax3.YAxis(2).Color = [0.70 0.10 0.10];
yyaxis(ax3,'left');
ylabel(ax3,'Individual energy (%)','FontSize',9,'FontWeight','bold');
xlabel(ax3,'Mode  i','FontSize',9,'FontWeight','bold');
title(ax3,'Mode energy distribution','FontSize',9.5,'FontWeight','bold');
set(ax3,'FontSize',8,'TickDir','out'); grid(ax3,'on'); xticks(ax3,1:n_check);

% Metrics annotation
annotation(fig,'textbox',[0.07 0.86 0.90 0.11], ...
    'String', sprintf(['Orthonormality check:  G = \\Phi^T\\Phi should equal I_{%d}\n' ...
        'Condition A (norm):   max |G_{ii}-1| = %.2e    RMS = %.2e\n' ...
        'Condition B (ortho):  max |G_{ij}|   = %.2e    RMS = %.2e    (i\\neq j)'], ...
        n_check, max_A, rms_A, max_B, rms_B), ...
    'FitBoxToText','off','BackgroundColor',[0.96 0.98 0.96], ...
    'EdgeColor',[0.30 0.55 0.30],'LineWidth',1.2,'FontSize',9.5, ...
    'FontName','Courier New','VerticalAlignment','middle','Interpreter','tex');

%% --- 5. Export ---
out_png = fullfile(data_folder, 'POD_orthonormality_check.png');
exportgraphics(fig, out_png, 'Resolution', 300, 'BackgroundColor','white');
fprintf('Figure saved: %s\n', out_png);
