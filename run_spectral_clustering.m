function labels = run_spectral_clustering(W, numClusters)
%RUN_SPECTRAL_CLUSTERING Path-safe spectral clustering helper.

W = double(W);
W(~isfinite(W)) = 0;
W = (W + W') / 2;

degree = sum(W, 2);
degree(degree <= 0) = eps;
DinvSqrt = diag(1 ./ sqrt(degree));
L = DinvSqrt * W * DinvSqrt;

[U, ~, ~] = svd(L, 'econ');
U = U(:, 1:numClusters);
U = U ./ max(sqrt(sum(U.^2, 2)), eps);

labels = kmeans(U, numClusters, ...
    'Replicates', 20, 'MaxIter', 1000, 'EmptyAction', 'singleton');
labels = labels(:);

end
