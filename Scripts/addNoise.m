function noisyHSI = addNoise(cleanHSI, sigma)
% addNoise: Adds Gaussian noise to a hyperspectral cube
%   cleanHSI : H x W x B double in [0,1]
%   sigma    : noise standard deviation (e.g. 0.05)
%   noisyHSI : H x W x B double, clipped to [0,1]

if nargin < 2
    sigma = 0.05;
end

noise    = sigma * randn(size(cleanHSI));
noisyHSI = cleanHSI + noise;
noisyHSI = max(0, min(1, noisyHSI));   % clip to valid range

fprintf('✅ Noise added | sigma = %.3f\n', sigma);
fprintf('   Actual noise std: %.4f\n', std(noise(:)));
end