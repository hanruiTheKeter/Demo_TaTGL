function [x,objV] = wshrinkObj(x,rho,sX,isWeight,mode)

if nargin < 4 || isempty(isWeight)
    isWeight = 0;
end
if nargin < 5 || isempty(mode)
    % mode = 1: lateral slice; mode = 2: frontal slice; mode = 3: top slice.
    mode = 1;
end

X = reshape(x, sX);
if mode == 1
    Y = X2Yi(X, 3);
elseif mode == 3
    Y = shiftdim(X, 1);
else
    Y = X;
end

% t-SVD tensor nuclear norm prox. With isWeight = 1, use the
% frequency-weighted threshold omega_l = 1 / (epsilon + ||Yhat_l||_F).
Yhat = fft(Y, [], 3);
objV = 0;
freqEps = 1e-8;

for i = 1:size(Yhat, 3)
    if isWeight == 1
        omega = 1 / (freqEps + norm(Yhat(:,:,i), 'fro'));
        tau = rho * omega;
    else
        omega = 1;
        tau = rho;
    end

    [uhat, shat, vhat] = svd(full(Yhat(:,:,i)), 'econ');
    sigma = diag(shat);

    sigma = max(sigma - tau, 0);
    objV = objV + omega * sum(sigma);
    Yhat(:,:,i) = uhat * diag(sigma) * vhat';
end

Y = ifft(Yhat, [], 3);
if mode == 1
    X = Yi2X(Y, 3);
elseif mode == 3
    X = shiftdim(Y, 2);
else
    X = Y;
end

x = real(X(:));

end
