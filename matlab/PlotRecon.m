clear all
close all
clc

projectRoot = fileparts(fileparts(mfilename('fullpath')));
dataDir = fullfile(projectRoot, 'data');
resultDir = fullfile(projectRoot, 'results', 'reconstructions');
% Set inputDir to a folder of custom, unsuffixed reconstructions to plot another run.
inputDir = resultDir;
useGeneric = isfile(fullfile(inputDir, 'recon_array_transformer_GCN.mat'));
%% Load data
% Load the reconstructed data and the real data
if useGeneric
    load(fullfile(inputDir, 'recon_array_transformer_GCN.mat'), 'recon_array_transformer_GCN');
    load(fullfile(inputDir, 'recon_array_LSTM.mat'), 'recon_array_LSTM');
    load(fullfile(inputDir, 'recon_array_DMD.mat'), 'recon_array_DMD');
    load(fullfile(inputDir, 'recon_array_koopman.mat'), 'recon_array_koopman');
    load(fullfile(inputDir, 'recon_array_VAR.mat'), 'recon_array_VAR');
    load(fullfile(inputDir, 'U_val.mat'), 'U_val');
else
    % The supplied healthy panels start at validation frame 201.
    loaded = load(fullfile(resultDir, 'recon_array_transformer_GCN_health_0520.mat'), 'recon_array_transformer_GCN_health_0520');
    recon_array_transformer_GCN = loaded.recon_array_transformer_GCN_health_0520;
    loaded = load(fullfile(resultDir, 'recon_array_LSTM_health_0520.mat'), 'recon_array_LSTM_health_0520');
    recon_array_LSTM = loaded.recon_array_LSTM_health_0520;
    loaded = load(fullfile(resultDir, 'recon_array_DMD_health_0520.mat'), 'recon_array_DMD_health_0520');
    recon_array_DMD = loaded.recon_array_DMD_health_0520;
    loaded = load(fullfile(resultDir, 'recon_array_koopman_health_0520.mat'), 'recon_array_koopman_health_0520');
    recon_array_koopman = loaded.recon_array_koopman_health_0520;
    loaded = load(fullfile(resultDir, 'recon_array_VAR_health_0520.mat'), 'recon_array_VAR_health_0520');
    recon_array_VAR = loaded.recon_array_VAR_health_0520;
    loaded = load(fullfile(resultDir, 'U_val_health.mat'), 'U_val_health');
    U_val = loaded.U_val_health(:, 201:end);
end  

%% Load geometry data
load(fullfile(dataDir, 'Ven.mat'), 'Ven');

%% Initialize variables
reconstructed_GCN = recon_array_transformer_GCN;% Reconstructed data
reconstructed_LSTM = recon_array_LSTM; 
reconstructed_DMD = recon_array_DMD;
reconstructed_VAR = recon_array_VAR;
reconstructed_koopman = recon_array_koopman;
real_data = U_val;  % Ground truth data

%% Create the video
outputDir = fullfile(projectRoot, 'runs', 'matlab');
if ~isfolder(outputDir), mkdir(outputDir); end
VideoName = fullfile(outputDir, 'Comparison_Reconstructed_vs_Real.avi');
Video = VideoWriter(VideoName);
Video.FrameRate = 5;  % Adjust frame rate as needed
open(Video);

f = figure;
f.Position = [100 100 1000 500]; % Set figure size

% Determine the color limits based on real data
color_limits = [min(real_data(:)), max(real_data(:))];


for t = 1:300  % Loop through all time steps
    % Plot 1: Real data (First row, first plot)
    subplot(2, 4, 1);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), real_data(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('Real Data (t = %d)', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Plot 2: Reconstructed data (GCN, Second row, first plot)
    subplot(2, 4, 2);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), reconstructed_GCN(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('KoopGT, t = %d', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Plot 3: Reconstructed data (Second row, third plot)
    subplot(2, 4, 5);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), reconstructed_koopman(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('Koopman, t = %d', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Plot 4: Reconstructed data (DMD, Second row, second plot)
    subplot(2, 4, 6);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), reconstructed_DMD(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('DMD, t = %d', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Plot 5: Reconstructed data (Method 3, Second row, third plot)
    subplot(2, 4, 7);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), reconstructed_VAR(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('VAR, t = %d', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Plot 5: Reconstructed data (Method 3, Second row, third plot)
    subplot(2, 4, 8);
    trisurf(Ven.faces, Ven.vertices(:, 1), Ven.vertices(:, 2), Ven.vertices(:, 3), reconstructed_LSTM(:, t));
    shading interp;
    colormap jet;
    caxis(color_limits);  % Apply the same color scale as real data
    axis off;
    view([128 7]);
    title(sprintf('LSTM, t = %d', t), 'FontSize', 15, 'FontWeight', 'bold');
    c.Label.String = 'Intensity';

    % Add a single colorbar for all subplots
    cb = colorbar('Position', [0.92, 0.2, 0.02, 0.6]);  % Adjust position
    cb.FontSize = 15;
    cb.FontWeight = 'bold';
    caxis(color_limits);  % Ensure consistent color scaling

    % Add a super title
    sgtitle('Comparison of Reconstructed vs Real Data', 'FontSize', 20, 'FontWeight', 'bold');

    % Capture the frame
    frame = getframe(f);
    writeVideo(Video, frame);
end

close(Video);