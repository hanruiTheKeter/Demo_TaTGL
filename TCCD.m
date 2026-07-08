function D_TCCD = TCCD(X, k, lambda)
% TCCD: Topologically Constrained Correlation Distance
% 
% Inputs:
%   X      : (N x M) 数据矩阵 (N 个样本, M 个基因/特征)
%   k      : KNN 的邻居数量 (默认: 20)
%   lambda : 拓扑惩罚强度 (默认: 2.0)

    if nargin < 3, lambda = 1; end
    if nargin < 2, k = 15; end

    k = max(1, round(k(1))); 

    [N, ~] = size(X);

    %% 1. 计算基础相关性距离 (Pearson Distance)
    % Z-score 
    X = zscore(X, 0, 2); 
    Corr = (X * X') / (size(X, 2) - 1);
    Corr = max(min(Corr, 1), -1);
    D_base = 1 - Corr;

    %% 2. 构建 K-近邻图 (KNN Graph)
    % 忽略对角线（自身不作为自己的邻居）
    D_base_temp = D_base;
    D_base_temp(1:N+1:end) = Inf; 
    D_base = D_base_temp;
    D_base = L2_distance_1(X', X');
    
    [~, idx] = sort(D_base, 2, 'ascend');
    knn_idx = idx(:, 1:k);

    row_idx = repmat((1:N)', 1, k);
    A = sparse(row_idx(:), knn_idx(:), 1, N, N);
    
    % 图的对称化（保证无向图的性质）
    A = max(A, A'); 

    %% 3. 高效计算共享近邻 (Shared Nearest Neighbors)
    % 稀疏矩阵相乘直接得到共同邻居数量
    SNN_count = A * A'; 
    SNN_count = full(SNN_count);

    % 计算重叠率 [0, 1]
    Overlap_Ratio = SNN_count / k;

    %% 4. 应用拓扑共形缩放 (Conformal Scaling)
    % 共享邻居越多，惩罚项越小，距离拉近
    Topology_Penalty = exp(-lambda * Overlap_Ratio);

    % 最终距离矩阵
    D_TCCD = D_base .* Topology_Penalty;

    % 确保对角线距离严格为 0
    D_TCCD(1:N+1:end) = 0;

end