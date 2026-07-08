clear;
clc;

rootDir = fileparts(mfilename('fullpath'));
addpath(genpath(rootDir));

datasetName = 'BIC';
datasetFile = fullfile(rootDir, 'data', [datasetName, '.mat']);

if ~exist(datasetFile, 'file')
    error('Dataset file not found: %s', datasetFile);
end

fprintf('\nRunning TaTGL on %s\n', datasetName);
loaded = load(datasetFile);

data = loaded.data;
response = loaded.Response;
numClusters = getClusterNumber(datasetName);

opts = getSurvivalOptions();
opts.response = response;

model = TaTGL(data, numClusters, opts);
best = model.best;

resultTable = table( ...
    {datasetName}, numClusters, best.alpha, best.lambda, ...
    best.pvalue, best.score, ...
    'VariableNames', {'Dataset', 'Clusters', 'Alpha', 'Lambda', 'PValue', 'Score'});

resultDir = fullfile(rootDir, 'results');
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

save(fullfile(resultDir, [datasetName, '_TaTGL_survival_result.mat']), ...
    'datasetName', 'numClusters', 'opts', 'model', 'resultTable', '-v7.3');
writetable(resultTable, fullfile(resultDir, 'TaTGL_survival_summary.csv'));

disp(resultTable);
fprintf('No-label survival demo finished. Results were saved to:\n%s\n', resultDir);


function numClusters = getClusterNumber(datasetName)
switch upper(datasetName)
    case 'BIC'
        numClusters = 3;
    otherwise
        numClusters = 3;
end
end


function opts = getSurvivalOptions()
opts = struct();
opts.k = 15;
opts.pho = 1;
opts.alpha_list = [0.1, 1, 5, 10, 30, 50];
opts.lambda_list = [0.1, 1, 5, 10, 30, 50];
opts.numIter = 10;
opts.rngSeed = 1;
opts.resetRngEachSearch = false;
end
