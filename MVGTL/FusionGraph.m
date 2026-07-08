function [Lfusion, VV, labels] = FusionGraph(S, numClusters, numViews)
% 融合多视图相似度矩阵，并进行谱聚类
%
% 输入:
%   S           - 1×numViews cell，每个元素是 n×n 的相似度矩阵
%   numClusters - 簇的个数
%   numViews    - 视图数
%
% 输出:
%   Lstar  - 融合后的归一化相似度矩阵
%   VV     - 谱嵌入（n×numClusters）
%   labels - 聚类标签 (n×1)

n = size(S{1},1);

% Step 1: 计算每个视图的对称归一化相似度矩阵
L = cell(1, numViews);
Lfusion = zeros(n);

for v = 1:numViews
    Dv = diag(sum(S{v},2));                     % 度矩阵
    Dv_inv_sqrt = diag(1 ./ sqrt(abs(diag(Dv)))); 
    Dv_inv_sqrt(isinf(Dv_inv_sqrt)) = 0;        % 避免除零
    Dv_inv_sqrt(isnan(Dv_inv_sqrt)) = 0;
    
    L{v} = Dv_inv_sqrt * S{v} * Dv_inv_sqrt;    % 归一化
    Lfusion = Lfusion + L{v};
end

% Step 2: 平均融合
Lfusion = Lfusion / numViews;

% Step 3: 谱分解，取前 numClusters 个特征向量
[U, ~, ~] = svd(Lfusion);
U = U(:, 1:numClusters);

% Step 4: 行归一化
VV = U ./ max(repmat(sqrt(sum(U.^2, 2)), 1, numClusters), 1e-10);

% Step 5: k-means 聚类
labels = kmeans(VV(:, 1:numClusters), numClusters, ...
                'Replicate', 10, 'emptyaction', 'singleton');

end
