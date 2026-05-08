function denoisedHSI = denoiseImage(net, noisyHSI, patchSize, stride)
% denoiseImage: Runs inference on a full HSI using overlapping tiles
%   net        : trained CNN (from trainNetwork)
%   noisyHSI   : H x W x B single or double
%   patchSize  : must match training patch size
%   stride     : step size (smaller = smoother blending, slower)
%   denoisedHSI: H x W x B denoised image

if nargin < 3; patchSize = 32; end
if nargin < 4; stride    = 16; end

noisyHSI = single(noisyHSI);
[H, W, B] = size(noisyHSI);

accumulator = zeros(H, W, B, 'single');
countMap    = zeros(H, W,    'single');

rowPositions = 1:stride:(H - patchSize + 1);
colPositions = 1:stride:(W - patchSize + 1);
totalTiles   = length(rowPositions) * length(colPositions);

fprintf('🔍 Denoising %d x %d x %d image using %d tiles...\n', H, W, B, totalTiles);

tileIdx = 0;
for r = rowPositions
    for c = colPositions
        rEnd = r + patchSize - 1;
        cEnd = c + patchSize - 1;

        tile     = noisyHSI(r:rEnd, c:cEnd, :);
        tilePred = predict(net, tile);

        accumulator(r:rEnd, c:cEnd, :) = accumulator(r:rEnd, c:cEnd, :) + tilePred;
        countMap(r:rEnd, c:cEnd)       = countMap(r:rEnd, c:cEnd) + 1;

        tileIdx = tileIdx + 1;
        if mod(tileIdx, 50) == 0
            fprintf('   Processed %d / %d tiles\n', tileIdx, totalTiles);
        end
    end
end

% Average overlapping predictions
for b = 1:B
    accumulator(:,:,b) = accumulator(:,:,b) ./ (countMap + eps);
end

denoisedHSI = max(0, min(1, accumulator));   % clip to [0,1]
fprintf('✅ Denoising complete.\n');
end