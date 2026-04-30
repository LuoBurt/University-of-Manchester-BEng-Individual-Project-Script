%% =========================================================
%% Appendix A1 – Data Reading and Pre-processing
%% Ahmed Body Wake: LES Pressure Data
%% =========================================================
%% Algorithm (two-pass, memory-efficient):
%%   Pass 1 – Read all VTK snapshot files in parallel (parfor),
%%            apply spatial downsampling, accumulate running sum
%%            for mean computation.  Write raw data to disk in
%%            chunks via a matfile object to avoid loading the
%%            entire dataset into RAM.
%%   Pass 2 – Re-read each chunk, subtract the pointwise temporal
%%            mean, and write the mean-removed data back to disk.
%%
%% Output:  X_global_MEAN_REMOVED_spatial_4x.mat
%%          Variable X_global  [N_space x N_t]  (single precision)
%%          Variable coords_global [N_space x 3] (x,y,z coordinates)
%% =========================================================

clear; clc;

%% --- 1. Configuration ---
data_root   = 'E:\Individual Project\POD spatial region';  % raw VTK files
output_dir  = 'E:\Individual Project\MATLAB data';
t_start     = 10.701;   % simulation start time (s)
t_end       = 22.899;   % simulation end time   (s)
dt          = 0.001;    % time step             (s)
ds_factor   = 4;        % spatial downsampling factor (keep every 4th node)
chunk_size  = 1000;     % snapshots processed per chunk (memory limit)

% Cross-section (y-plane) identifiers
plane_suffixes = {'-0048','-0042','-0036','-0024','-0012', ...
                  '0','0012','0024','0036','0042','0048','0060'};
n_planes   = length(plane_suffixes);
time_steps = t_start : dt : t_end;
N_t        = length(time_steps);
n_chunks   = ceil(N_t / chunk_size);

%% --- 2. Spatial dimension scan (first snapshot only) ---
% Read one snapshot per plane to determine the number of nodes
% after downsampling and to record the global index ranges.
node_orig    = zeros(n_planes, 1);
node_ds      = zeros(n_planes, 1);
ds_idx_cell  = cell(n_planes, 1);

for p = 1:n_planes
    vtk_file = sprintf('p_y%s.vtk', plane_suffixes{p});
    t0 = round(time_steps(1), 3);
    path0 = fullfile(data_root, num2str(floor(t0*10)), sprintf('%.3f',t0), vtk_file);
    [~, p_vals] = read_p_vtk_fast(path0);
    idx = 1:ds_factor:length(p_vals);
    node_orig(p)   = length(p_vals);
    node_ds(p)     = length(idx);
    ds_idx_cell{p} = idx;
end

N_space     = sum(node_ds);
plane_start = cumsum([1; node_ds(1:end-1)]);
plane_end   = cumsum(node_ds);

%% --- 3. Pre-allocate output file on disk ---
out_file = fullfile(output_dir, ...
    sprintf('X_global_MEAN_REMOVED_spatial_%dx.mat', ds_factor));
if isfile(out_file), delete(out_file); end
mo = matfile(out_file, 'Writable', true);
mo.X_global      = single(zeros(N_space, N_t));   % pre-allocated on disk
mo.coords_global = single(zeros(N_space, 3));

%% --- 4. Pass 1 – Parallel read and chunk write ---
% Start MATLAB parallel pool (default local configuration).
if isempty(gcp('nocreate')), parpool; end

sum_pressure = zeros(N_space, 1, 'single');  % accumulator for mean

for ci = 1:n_chunks
    i1 = (ci-1)*chunk_size + 1;
    i2 = min(ci*chunk_size, N_t);
    t_chunk = time_steps(i1:i2);
    nc      = length(t_chunk);

    chunk_cell = cell(n_planes, 1);

    % Parallel read across planes for all snapshots in this chunk
    parfor p = 1:n_planes
        vtk_name = sprintf('p_y%s.vtk', plane_suffixes{p});
        idx      = ds_idx_cell{p};
        buf      = zeros(node_ds(p), nc, 'single');

        for k = 1:nc
            t_k  = round(t_chunk(k), 3);
            path = fullfile(data_root, num2str(floor(t_k*10)), ...
                            sprintf('%.3f',t_k), vtk_name);
            [~, pv] = read_p_vtk_fast(path);
            buf(:,k) = pv(idx);
        end
        chunk_cell{p} = buf;
    end

    % Assemble global chunk matrix [N_space x nc]
    X_chunk = zeros(N_space, nc, 'single');
    for p = 1:n_planes
        X_chunk(plane_start(p):plane_end(p), :) = chunk_cell{p};
    end

    sum_pressure = sum_pressure + sum(X_chunk, 2);  % running spatial sum
    mo.X_global(:, i1:i2) = X_chunk;               % write chunk to disk
end

%% --- 5. Pass 2 – Mean subtraction ---
% Eq. (4.3.1):  p'(x,t) = p(x,t) - (1/N_t) * sum_t p(x,t)
p_mean = sum_pressure / N_t;   % pointwise temporal mean [N_space x 1]

for ci = 1:n_chunks
    i1 = (ci-1)*chunk_size + 1;
    i2 = min(ci*chunk_size, N_t);
    X_chunk = mo.X_global(:, i1:i2);
    X_chunk = X_chunk - p_mean;             % subtract mean from each snapshot
    mo.X_global(:, i1:i2) = single(real(X_chunk));
end

%% --- 6. Save spatial coordinates and metadata ---
% Read coordinates from the first snapshot of each plane
coords = zeros(N_space, 3, 'single');
for p = 1:n_planes
    vtk_name = sprintf('p_y%s.vtk', plane_suffixes{p});
    t0 = round(time_steps(1), 3);
    path0 = fullfile(data_root, num2str(floor(t0*10)), sprintf('%.3f',t0), vtk_name);
    [c_full, ~] = read_p_vtk_fast(path0);
    coords(plane_start(p):plane_end(p), :) = c_full(ds_idx_cell{p}, :);
end
mo.coords_global = coords;

% Save metadata alongside the snapshot matrix
save(out_file, 'time_steps','plane_suffixes', ...
     'plane_start_idx','plane_end_idx','plane_num_nodes', ...
     'ds_factor', '-append', '-v7.3');

delete(gcp('nocreate'));
fprintf('Pre-processing complete. Output: %s\n', out_file);
