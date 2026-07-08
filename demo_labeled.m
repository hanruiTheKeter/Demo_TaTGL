clear;
clc;

rootDir = fileparts(mfilename('fullpath'));
addpath(genpath(rootDir));

datasetName = 'BRCA_M';
datasetFile = fullfile(rootDir, 'data', [datasetName, '.mat']);

if ~exist(datasetFile, 'file')
    error('Dataset file not found: %s', datasetFile);
end

fprintf('\nRunning TaTGL on %s\n', datasetName);
loaded = load(datasetFile);

data = loaded.data;
label = getDatasetLabel(loaded);
numClusters = numel(unique(label));

opts = getLabeledOptions(datasetName);
opts.label = label;

model = TaTGL(data, numClusters, opts);
best = model.best;

resultTable = table( ...
    {datasetName}, numClusters, best.alpha, best.lambda, ...
    best.result.ACC, best.result.NMI, best.result.Purity, ...
    'VariableNames', {'Dataset', 'Clusters', 'Alpha', 'Lambda', 'ACC', 'NMI', 'Purity'});

resultDir = fullfile(rootDir, 'results');
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

save(fullfile(resultDir, [datasetName, '_TaTGL_labeled_result.mat']), ...
    'datasetName', 'numClusters', 'opts', 'model', 'resultTable', '-v7.3');
writetable(resultTable, fullfile(resultDir, 'TaTGL_labeled_summary.csv'));

disp(resultTable);
fprintf('Labeled demo finished. Results were saved to:\n%s\n', resultDir);


function label = getDatasetLabel(loaded)
if isfield(loaded, 'truelabel') && ~isempty(loaded.truelabel)
    label = loaded.truelabel{1};
elseif isfield(loaded, 'label') && ~isempty(loaded.label)
    label = loaded.label;
else
    error('The dataset must contain truelabel or label for this demo.');
end

label = label(:);
if min(label) == 0
    label = label + 1;
end
end


function opts = getLabeledOptions(datasetName)
opts = struct();
opts.pho = 1;
opts.numIter = 10;
opts.rngSeed = 1;

switch upper(datasetName)
    case 'BRCA_M'
        opts.k = 20;
        opts.alpha_list = 0.2;
        opts.lambda_list = [15, 20, 25];
        opts.resetRngEachSearch = true;
    otherwise
        opts.k = 15;
        opts.alpha_list = [0.1, 1, 5, 10, 30, 50];
        opts.lambda_list = [0.1, 1, 5, 10, 30, 50];
        opts.resetRngEachSearch = false;
end
end
