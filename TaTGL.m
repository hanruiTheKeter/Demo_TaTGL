function model = TaTGL(data, numClusters, opts)
%TATGL Complete tensor adaptive graph learning model.
%
% The model first learns one TPGL graph per omics view, then searches the
% frequency-weighted t-SVD MVGTL hyperparameter grid and returns the best
% result.
%
% Best-result criterion:
%   - labeled data: maximize ACC.
%   - survival data: minimize log-rank p-value.

if nargin < 3
    opts = struct();
end

opts = fillDefaultOptions(opts);
if isfield(opts, 'rngSeed') && ~isempty(opts.rngSeed) && ...
        isnumeric(opts.rngSeed) && isscalar(opts.rngSeed) && isfinite(opts.rngSeed)
    rng(opts.rngSeed);
end

hasLabel = isfield(opts, 'label') && ~isempty(opts.label);
hasResponse = isfield(opts, 'response') && ~isempty(opts.response);

if hasLabel
    label = opts.label(:);
else
    label = [];
end

if hasResponse
    response = opts.response;
else
    response = [];
end

fprintf('TaTGL: preprocessing %d views.\n', length(data));
X = NormalizeFeature(data, length(data));

S = cell(1, length(X));
for v = 1:length(X)
    [~, S{v}] = TPGL(X{v}', opts.k);
end

numAlpha = length(opts.alpha_list);
numLambda = length(opts.lambda_list);

grid = cell(numAlpha, numLambda);
scoreGrid = nan(numAlpha, numLambda);
accGrid = nan(numAlpha, numLambda);
pvalueGrid = nan(numAlpha, numLambda);

best.score = -inf;
best.alpha = [];
best.lambda = [];
best.index = [];
best.result = [];
best.graph = [];
best.labels = [];
best.pvalue = NaN;

for ia = 1:numAlpha
    for il = 1:numLambda
        alpha = opts.alpha_list(ia);
        lambda = opts.lambda_list(il);

        fprintf('TaTGL search: alpha=%.4g, lambda=%.4g ...\n', alpha, lambda);

        item = struct();
        item.alpha = alpha;
        item.lambda = lambda;

        if opts.resetRngEachSearch
            rng(opts.rngSeed);
        end

        if hasLabel
            [item.result, item.learnedGraphs, item.labels] = ...
                MVGTL(S, label, alpha, lambda, opts.pho, opts.numIter);
            item.score = item.result.ACC;
            item.pvalue = NaN;
            accGrid(ia, il) = item.result.ACC;
        else
            item.graph = MVGTL_up(S, alpha, lambda, opts.pho, numClusters, opts.numIter);
            item.labels = run_spectral_clustering(item.graph, numClusters);
            item.result = [];

            if hasResponse
                item.pvalue = evaluateSurvival(response, item.labels);
                item.score = -item.pvalue;
                pvalueGrid(ia, il) = item.pvalue;
            else
                item.pvalue = NaN;
                item.score = 0;
            end
        end

        grid{ia, il} = item;
        scoreGrid(ia, il) = item.score;

        if item.score > best.score
            best.score = item.score;
            best.alpha = alpha;
            best.lambda = lambda;
            best.index = [ia, il];
            best.result = item.result;
            best.labels = item.labels;
            best.pvalue = item.pvalue;

            if hasLabel
                best.graph = item.learnedGraphs;
            else
                best.graph = item.graph;
            end
        end
    end
end

model.method = 'TaTGL';
model.options = opts;
model.X = X;
model.S = S;
model.grid = grid;
model.scoreGrid = scoreGrid;
model.accGrid = accGrid;
model.pvalueGrid = pvalueGrid;
model.best = best;

if hasLabel
    fprintf('Best TaTGL: alpha=%.4g, lambda=%.4g, ACC=%.4f.\n', ...
        best.alpha, best.lambda, best.result.ACC);
elseif hasResponse
    fprintf('Best TaTGL: alpha=%.4g, lambda=%.4g, log-rank p=%.4g.\n', ...
        best.alpha, best.lambda, best.pvalue);
end

end

function opts = fillDefaultOptions(opts)
if ~isfield(opts, 'k') || isempty(opts.k)
    opts.k = 15;
end
if ~isfield(opts, 'pho') || isempty(opts.pho)
    opts.pho = 1;
end
if ~isfield(opts, 'alpha_list') || isempty(opts.alpha_list)
    opts.alpha_list = [0.1, 1, 5, 10, 30, 50];
end
if ~isfield(opts, 'lambda_list') || isempty(opts.lambda_list)
    opts.lambda_list = [0.1, 1, 5, 10, 30, 50];
end
if ~isfield(opts, 'numIter') || isempty(opts.numIter)
    opts.numIter = 10;
end
if ~isfield(opts, 'rngSeed') || isempty(opts.rngSeed)
    opts.rngSeed = 1;
end
if ~isfield(opts, 'resetRngEachSearch') || isempty(opts.resetRngEachSearch)
    opts.resetRngEachSearch = false;
end
end

function p = evaluateSurvival(response, labels)
group = arrayfun(@num2str, labels, 'UniformOutput', false);
p = MatSurv(response(:,1), response(:,2), group, 'NoPlot', true, 'Print', false);
end
