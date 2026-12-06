clear all
close all
clc

projectRoot = fileparts(fileparts(mfilename('fullpath')));
dataDir = fullfile(projectRoot, 'data');
resultDir = fullfile(projectRoot, 'results', 'reconstructions');
%% Load data
% Load the reconstructed data and the real data
load(fullfile(resultDir, 'recon_array_transformer_GCN_health_0520.mat'), 'recon_array_transformer_GCN_health_0520');
load(fullfile(resultDir, 'recon_array_LSTM_health_0520.mat'), 'recon_array_LSTM_health_0520');
load(fullfile(resultDir, 'recon_array_DMD_health_0520.mat'), 'recon_array_DMD_health_0520');
load(fullfile(resultDir, 'recon_array_koopman_health_0520.mat'), 'recon_array_koopman_health_0520');
load(fullfile(resultDir, 'recon_array_VAR_health_0520.mat'), 'recon_array_VAR_health_0520');
load(fullfile(resultDir, 'U_val_health.mat'), 'U_val_health');

%% Load geometry data
load(fullfile(dataDir, 'Ven.mat'), 'Ven');

%% Initialize variables
reconstructed_GCN      = recon_array_transformer_GCN_health_0520;  % GCN reconstruction
reconstructed_LSTM     = recon_array_LSTM_health_0520;
reconstructed_DMD      = recon_array_DMD_health_0520;
reconstructed_koopman  = recon_array_koopman_health_0520;
reconstructed_VAR      = recon_array_VAR_health_0520;
real_data              = U_val_health(:, 201:end);                        % Ground truth (:, 201:end) for health

%% Define color limits across all data (real + reconstructions)
all_data = [real_data(:); ...
            reconstructed_GCN(:); ...
            reconstructed_LSTM(:); ...
            reconstructed_DMD(:); ...
            reconstructed_koopman(:); ...
            reconstructed_VAR(:)];
color_limits = [min(real_data(:)), max(real_data(:))];

%% Define time steps (indices) in your data array corresponding to
% t = 0, 50, 100, 150, 200, 250, 300
% Adjust if your indexing starts at 1 and your "t=0" is stored in index 1, etc.
% For example, if your 0th time-step is index 1 in MATLAB, then:
timeSteps = [1, 10, 50, 70, 100, 200, 250, 300];
timeLabels = [1, 10, 50, 70, 100, 200, 250, 300]; % for plotting text

%% Organize the models in cell arrays for easy plotting
modelData  = {
    real_data, ...
    reconstructed_GCN, ...
    reconstructed_LSTM, ...
    reconstructed_DMD, ...
    reconstructed_koopman, ...
    reconstructed_VAR
};

modelNames = {
    'Real HSP', ...
    'TK-GCN', ...
    'LSTM', ...
    'DMD', ...
    'Koopman', ...
    'VAR'
};

%% Make a single figure with 6 rows (top = real) and 7 columns (the time snapshots)
figure('Units', 'normalized', 'Position', [0.05 0.05 0.9 0.85]);

numModels = length(modelNames);  % 6
numTimes  = length(timeSteps);   % 7

figure('Units','normalized','Position',[0.1 0.1 0.75 0.7]);
t = tiledlayout(numModels, numTimes, 'TileSpacing','none', 'Padding','none');

for r = 1:numModels
    thisData = modelData{r};  % Pick the data for the current method
    
    for c = 1:numTimes
        % Get the time index in the data array
        tIdx = timeSteps(c);
        
        % Create the appropriate subplot
        subplot(numModels, numTimes, (r-1)*numTimes + c)
        
        % Plot the HSP on the heart mesh
        trisurf(Ven.faces, ...
                Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), ...
                thisData(:, tIdx));
        shading interp;
        colormap jet;
        clim(color_limits);
        axis off;
        view([128 7]);
        

        % Column titles on top row
        if r == 1
            title(sprintf('t = %d', timeLabels(c)), 'FontSize', 10, 'FontWeight','bold');
        end
        
        % Row label on the leftmost column
        if c == 1
            % Create a Y-label with the model name
            ylb = ylabel(modelNames{r}, ...
                         'FontSize', 10, ...
                         'FontWeight', 'bold', ...
                         'Rotation', 0, ...    % Make text horizontal
                         'VerticalAlignment', 'middle');
            
            % Move the label leftward so it isn't cut off
            set(ylb, 'Units', 'normalized', 'Position', [-0.15, 0.5, 0]);
            % Adjust the -0.15 as needed so it is visible on your screen
        end
    end
end

% Add a single colorbar for all subplots
% (Position will likely need small adjustments depending on your screen)
cb = colorbar('Position', [0.92 0.2 0.02 0.6]);
cb.Label.String = 'Intensity';
cb.FontSize = 10;
cb.FontWeight = 'bold';

% Add an overall title
sgtitle('Comparison of True vs. Predicted Heart Surface Potentials','FontSize',12,'FontWeight','bold');

exportgraphics(gcf, 'HSP_health_0520.png', 'Resolution', 300);
