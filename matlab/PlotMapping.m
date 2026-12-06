clear all
close all
clc
projectRoot = fileparts(fileparts(mfilename('fullpath')));
dataDir = fullfile(projectRoot, 'data');
resultDir = fullfile(projectRoot, 'results', 'reconstructions');
% Set inputDir to a folder of custom, unsuffixed reconstructions to plot another run.
inputDir = resultDir;
useGeneric = isfile(fullfile(inputDir, 'recon_array_transformer_GCN.mat'));
%%
load(fullfile(dataDir, 'Ven.mat'), 'Ven');

if useGeneric
    load(fullfile(inputDir, 'recon_array_transformer_GCN.mat'), 'recon_array_transformer_GCN');
else
    % The supplied healthy panels start at validation frame 201.
    loaded = load(fullfile(resultDir, 'recon_array_transformer_GCN_health_0520.mat'), 'recon_array_transformer_GCN_health_0520');
    recon_array_transformer_GCN = loaded.recon_array_transformer_GCN_health_0520;
end

color_true = recon_array_transformer_GCN;

color = color_true;
%%
for j=100%1:size(color,2)
    trisurf(Ven.faces,Ven.vertices(:,1),Ven.vertices(:,2),Ven.vertices(:,3),color(:,j));   
    shading interp
    colormap jet
    axis off
    view([110 13])  
    drawnow
end




