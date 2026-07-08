function [L, W_sym] = TPGL(Data, k)
% 基于 k 近邻的图学习
%
% 输入:
%   Data - n×d 数据矩阵 (n: 样本数, d: 特征数)
%   k    - 近邻数
%
% 输出:
%   L     - 图拉普拉斯矩阵
%   W_sym - 对称化的相似度矩阵

mu    = 1.0;   % 缩放参数
alpha = 1.0;   % 平滑参数

n = size(Data,1);

% Step 1: TCCD距离矩阵 (n×n)
%distMat = L2_distance_1(Data', Data'); 
distMat = TCCD(Data, Data);   % Data' 是 d×n

% Step 2: 对距离加权排序，找到每个点的 k 近邻
[~, idx] = sort(mu * distMat, 2);

% Step 3: 构造相似度矩阵 W
W = zeros(n,n);

for i = 1:n
    % 第 i 个点的 k 近邻索引（跳过自身 idx(i,1)）
    neighbors = idx(i, 2:k+1);  
    
    % 邻居的距离
    dxi = distMat(i, neighbors);
    
    % 平均距离（用于缩放）
    distK = sum(dxi / alpha) / k;
    
    % 计算与所有点的相似度分数
    d = distK - distMat(i,:);
    d(d <= 0) = 0;  % 截断为非负
    d(i) = 0;       % 自环权重设为 0
    
    % 归一化
    W(i,:) = d ./ sum(d);
end

% Step 4: 对称化
W_sym = (W + W') / 2;

% Step 5: 构造图拉普拉斯矩阵 L = D - W
D = diag(sum(W_sym,2));
L = D - W_sym;

end


