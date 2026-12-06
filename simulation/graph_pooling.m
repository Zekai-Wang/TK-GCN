%% Script: plot_subsampled_knn_heart_script.m
% Run this script directly (no function).
% It loads a heart mesh, samples points, builds a KNN graph, plots it,
% sets a custom az/el view, and saves the figure as a JPG.

%% 1) Parameters (adjust as needed)
azVal       = -47.8080;  % Desired azimuth angle
elVal       = -12.0955;  % Desired elevation angle
outFilename = 'subsampled_heart_graph_3rd.jpg';  % Output JPG filename
nSub        = 50;      % Number of sampled vertices
K           = 5;         % Each node's K nearest neighbors

%% 2) Load the heart mesh
simulationDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(simulationDir);
load(fullfile(projectRoot, 'data', 'Ven.mat'), 'Ven');   % => Ven.faces (Mx3), Ven.vertices (Nx3)
all_coords = Ven.vertices; 
N = size(all_coords,1);

%% 3) Randomly subsample a smaller set of nodes
idx = randperm(N, nSub);
coordsSub = all_coords(idx, :);  % (nSub x 3)

%% 4) Build a KNN adjacency for the subsampled nodes
A_knn = build_knn_adjacency(coordsSub, K);

%% 5) Plot the resulting 3D graph
figure('Units','normalized','Position',[0.2,0.2,0.5,0.6]);
G_knn = graph(A_knn);
plot(G_knn, ...
    'XData', coordsSub(:,1), ...
    'YData', coordsSub(:,2), ...
    'ZData', coordsSub(:,3), ...
    'MarkerSize', 3, ...
    'NodeColor','black', ...
    'EdgeColor',[0,0,0], ...
    'LineWidth',1, ...
    'NodeLabel',{});
axis equal off;

% Set custom az/el view
view(azVal, elVal);
title(sprintf('Subsampled Heart Graph with %d nodes (K=%d)', nSub, K));

%% 6) Save the figure as a JPG at 300 DPI
outputDir = fullfile(projectRoot, 'runs', 'matlab');
if ~isfolder(outputDir), mkdir(outputDir); end
outFilename = fullfile(outputDir, outFilename);
print(gcf, '-djpeg', '-r300', outFilename);

disp(['Saved figure to: ', outFilename]);


%% Local function: build_knn_adjacency
function A = build_knn_adjacency(coords, K)
    % coords: (nSub x 3) array of 3D coordinates
    % K: number of nearest neighbors per node
    % Returns A: (nSub x nSub) logical adjacency for the KNN graph
    
    nSub = size(coords,1);
    A = false(nSub,nSub);

    % Compute pairwise distances (O(nSub^2))
    D = squareform(pdist(coords));  % each entry = distance between points

    for i = 1:nSub
        [~, idxSorted] = sort(D(i,:), 'ascend');
        % Exclude itself (distance=0); pick next K neighbors
        neighbors = idxSorted(2:(K+1));
        A(i, neighbors) = true;
    end
    
    % Make adjacency symmetric
    A = A | A';
end
