function [Result,A,predictLabel] = MVGTL(S,truelabel,alpha,lambda,pho,numIter,isWeight)
if nargin < 7 || isempty(isWeight)
    isWeight = 1;
end

numViews     = length(S);
numClusters  = length(unique(truelabel));
numSamples   = length(truelabel);

rho_scale = 2;

A = S;
P_aux = cell(1, numViews);
Q_dual = cell(1, numViews);

for v = 1:numViews
    P_aux{v} = A{v};
    Q_dual{v} = zeros(numSamples, numSamples);
    A{v}(1:numSamples+1:end) = 0;
end

tensorShape = [numSamples, numSamples, numViews];

for iter = 1:numIter
    % Update graph matrices by row-wise simplex projection with zero diagonal.
    for v = 1:numViews
        B_update = P_aux{v} - Q_dual{v} / pho;
        for j = 1:numSamples
            rowCandidate = (pho * B_update(j,:) + S{v}(j,:)) / (2*alpha + pho);
            rowMask = true(1, numSamples);
            rowMask(j) = false;
            A{v}(j,rowMask) = EProjSimplex_new(rowCandidate(rowMask));
            A{v}(j,j) = 0;
        end
    end

    % Update auxiliary tensor by t-SVD thresholding.
    A_tensor = cat(3, A{:});
    Q_tensor = cat(3, Q_dual{:});

    flatA = A_tensor(:);
    flatQ = Q_tensor(:);

    % isWeight = 1 uses omega_l = 1 / (epsilon + ||Mhat_l||_F).
    [shrinkVec, ~] = wshrinkObj(flatA + flatQ / pho, lambda/pho, tensorShape, isWeight, 3);

    P_tensor = reshape(shrinkVec, tensorShape);
    for v = 1:numViews
        P_aux{v} = P_tensor(:,:,v);
    end

    % Update Lagrange multiplier and penalty parameter.
    for v = 1:numViews
        Q_dual{v} = Q_dual{v} + pho * (A{v} - P_aux{v});
    end
    pho = pho * rho_scale;
end

[~,~,predictLabel] = FusionGraph(A, numClusters, numViews);
Result = ClusteringMeasure_new(truelabel, predictLabel);

end
