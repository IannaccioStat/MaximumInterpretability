%% ========================================================================
%  FIGURE 5: FACTOR RETENTION & INTERPRETABILITY DIAGNOSTICS (fig5.m)
%  ========================================================================
%  Description:
%    Executes a dual-criterion dimensionality evaluation to determine the 
%    optimal number of retained latent factors (q*). The script integrates:
%      1. Empirical Scree Analysis vs. Parallel Analysis (PA) null model 
%         simulations (50 iterations) and Kaiser's Criterion (\lambda = 1).
%      2. Multi-Metric Interpretability Profiling across q \in [1, Q_max]
%         evaluating Explained Common Variance (ECV), Generalized Gini-
%         Simpson Sparsity (GS_w), and a unified Composite Index.
%
%  Data Inputs:
%    - X : Raw observation matrix (N x J) or Correlation Matrix (J x J)
%
%  Outputs:
%    - (Figure 5)
%    - ProfileTable : Summary table of interpretability metrics across q
%  ========================================================================

clearvars -except X; clc; close all;

%% 1. CONFIGURATION & DATA INITIALIZATION
WineData; % Load raw measurement dataset
Q_max = 13; % Upper bound for factor retention evaluation
interp_opts = struct('weights', 'orthogonalized');

[N, J] = size(X);

% Determine input matrix type (Raw Data vs. Pre-computed Correlation Matrix)
if N == J && isequal(X, X') && all(abs(diag(X) - 1) < 1e-5)
    R = X;
    N_obs = 500; % Fallback effective sample size for PA
else
    R = corr(X, 'Rows', 'pairwise');
    N_obs = N;
end

Q_max = min(Q_max, J);

%% 2. EIGENDECOMPOSITION & PARALLEL ANALYSIS (PA)
[V, D] = eig(R);
[d_sorted, idx] = sort(diag(D), 'descend');
d_sorted = max(d_sorted, 0); % Truncate machine-precision negative eigenvalues
V_sorted = V(:, idx);
eigenvals_data = d_sorted;

% Monte Carlo Parallel Analysis Simulation (Null Synthetic Spectrum)
n_sims = 50;
sim_eigs = zeros(J, n_sims);
rng(42, 'twister'); % Replicability seed

for s = 1:n_sims
    X_null = randn(N_obs, J);
    R_null = corr(X_null);
    sim_eigs(:, s) = sort(eig(R_null), 'descend');
end
eigenvals_pa = mean(sim_eigs, 2);

%% 3. FACTOR EXTRACTION & INTERPRETABILITY EVALUATION
ecv_vec   = zeros(Q_max, 1);
gsw_vec   = zeros(Q_max, 1);
index_vec = zeros(Q_max, 1);

for q = 1:Q_max
    % Extract principal axis unrotated factor pattern matrix
    L_q = V_sorted(:, 1:q) * diag(sqrt(d_sorted(1:q)));
    Phi_q = eye(q); % Default orthogonal manifold assumption
    
    try
        rep = interp(L_q, Phi_q, interp_opts);
        ecv_vec(q)   = rep.CoreMetrics.ECV;
        gsw_vec(q)   = rep.CoreMetrics.GS_w;
        index_vec(q) = rep.CoreMetrics.Index;
    catch ME
        warning('interp.m failed at q = %d: %s', q, ME.message);
        ecv_vec(q)   = NaN;
        gsw_vec(q)   = NaN;
        index_vec(q) = NaN;
    end
end

%% 4. NUMERICAL PROFILE REPORTING
ProfileTable = table((1:Q_max)', ecv_vec, gsw_vec, index_vec, ...
    'VariableNames', {'q', 'ECV', 'GS_w', 'CompositeIndex'});

fprintf('\n=======================================================================\n');
fprintf('     FIGURE 5: INTERPRETABILITY & RETENTION PROFILE ACROSS Q\n');
fprintf('=======================================================================\n');
disp(ProfileTable);

% Identify maximum composite index within candidate region
[~, q_opt] = max(index_vec);

%% 5. PUBLICATION-QUALITY GRAPHICAL RENDER (FIGURE 5)
% Palette Definition (Colorblind-Safe)
c_blue   = [0.12, 0.31, 0.58];
c_red    = [0.80, 0.22, 0.20];
c_green  = [0.15, 0.51, 0.28];
c_orange = [0.85, 0.45, 0.10];
c_purple = [0.45, 0.18, 0.62];
c_band   = [0.88, 0.92, 0.96];

% Render Figure Canvas
hFig = figure('Name', 'Figure 5: Factor Retention Diagnostics', ...
              'Color', [1 1 1], ...
              'Units', 'inches', ...
              'Position', [1, 1, 10.5, 4.5]);

x_band = [2 4 4 2]; % Candidate zone highlight (q = 2 to 4)

% -------------------------------------------------------------------------
% PANEL A: SCREE PLOT & PARALLEL ANALYSIS
% -------------------------------------------------------------------------
ax1 = subplot(1, 2, 1);
hold(ax1, 'on'); grid(ax1, 'on'); box(ax1, 'on');

y_lim1 = [0, max(eigenvals_data) * 1.05];

% Highlight Candidate Domain
patch(ax1, x_band, [y_lim1(1) y_lim1(1) y_lim1(2) y_lim1(2)], c_band, ...
    'EdgeColor', 'none', 'FaceAlpha', 0.6, 'HandleVisibility', 'off');

% Data Curves
plot(ax1, 1:J, eigenvals_data, '-o', 'Color', c_blue, ...
    'LineWidth', 1.8, 'MarkerSize', 6, 'MarkerFaceColor', c_blue, ...
    'DisplayName', 'Empirical Eigenvalues');

plot(ax1, 1:J, eigenvals_pa, '--s', 'Color', c_red, ...
    'LineWidth', 1.5, 'MarkerSize', 5, 'MarkerFaceColor', c_red, ...
    'DisplayName', 'Parallel Analysis (Mean)');

line(ax1, [0.5, J + 0.5], [1 1], 'Color', [0.4 0.4 0.4], 'LineStyle', ':', ...
    'LineWidth', 1.2, 'DisplayName', 'Kaiser Criterion (\lambda = 1)');

% Panel A Formatting
title(ax1, '(a) Eigenvalue Spectrum & Parallel Analysis', 'FontSize', 11, 'FontWeight', 'bold');
xlabel(ax1, 'Number of Retained Factors (q)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel(ax1, 'Eigenvalue Magnitude (\lambda)', 'FontSize', 10, 'FontWeight', 'bold');
xlim(ax1, [0.5, min(J, Q_max + 0.5)]);
ylim(ax1, y_lim1);
set(ax1, 'FontName', 'Helvetica', 'FontSize', 9, 'LineWidth', 1.0);
legend(ax1, 'Location', 'northeast', 'Frame', 'on');

% -------------------------------------------------------------------------
% PANEL B: MULTI-METRIC INTERPRETABILITY PROFILE
% -------------------------------------------------------------------------
ax2 = subplot(1, 2, 2);
hold(ax2, 'on'); grid(ax2, 'on'); box(ax2, 'on');

% Highlight Candidate Domain
patch(ax2, x_band, [0 0 1.05 1.05], c_band, ...
    'EdgeColor', 'none', 'FaceAlpha', 0.6, 'HandleVisibility', 'off');

% Metric Profiles
plot(ax2, 1:Q_max, ecv_vec, '-^', 'Color', c_green, 'LineWidth', 1.6, ...
    'MarkerSize', 5, 'MarkerFaceColor', c_green, 'DisplayName', 'ECV');

plot(ax2, 1:Q_max, gsw_vec, '-s', 'Color', c_orange, 'LineWidth', 1.6, ...
    'MarkerSize', 5, 'MarkerFaceColor', c_orange, 'DisplayName', 'GS_w');

plot(ax2, 1:Q_max, index_vec, '-o', 'Color', c_purple, 'LineWidth', 2.2, ...
    'MarkerSize', 7, 'MarkerFaceColor', c_purple, 'DisplayName', 'Composite Index');

% Optimal Candidate Marker Annotation
plot(ax2, q_opt, index_vec(q_opt), 'ko', 'MarkerSize', 11, ...
    'LineWidth', 1.5, 'HandleVisibility', 'off');

% Panel B Formatting
title(ax2, '(b) Multi-Metric Interpretability Profile', 'FontSize', 11, 'FontWeight', 'bold');
xlabel(ax2, 'Number of Factors (q)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel(ax2, 'Metric Score', 'FontSize', 10, 'FontWeight', 'bold');
xlim(ax2, [0.5, Q_max + 0.5]);
ylim(ax2, [0, 1.05]);
set(ax2, 'FontName', 'Helvetica', 'FontSize', 9, 'LineWidth', 1.0);
legend(ax2, 'Location', 'southeast', 'Frame', 'on');

% Fine-Tune Layout Spacing
sgtitle(hFig, 'Figure 5: Factor Retention and Interpretability Analysis', ...
    'FontName', 'Helvetica', 'FontSize', 13, 'FontWeight', 'bold');

% Optional Vector Export Execution
% exportgraphics(hFig, 'Figure5_FactorRetention.pdf', 'ContentType', 'vector');
