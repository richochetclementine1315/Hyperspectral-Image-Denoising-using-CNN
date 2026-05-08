function [XPatches, YPatches] = extractPatches(noisyHSI, cleanHSI, patchSize, stride)
% extractPatches with augmentation (flip + rotate) to multiply patch count

if nargin < 3; patchSize = 32; end
if nargin < 4; stride    = 8;  end   % tighter stride = more patches

[H, W, B] = size(cleanHSI);

rowPositions = 1:stride:(H - patchSize + 1);
colPositions = 1:stride:(W - patchSize + 1);
numBase      = length(rowPositions) * length(colPositions);
numAug       = 4;   % original + flipLR + flipUD + rot90
numTotal     = numBase * numAug;

XPatches = zeros(patchSize, patchSize, B, numTotal, 'single');
YPatches = zeros(patchSize, patchSize, B, numTotal, 'single');

idx = 1;
for r = rowPositions
    for c = colPositions
        xp = single(noisyHSI(r:r+patchSize-1, c:c+patchSize-1, :));
        yp = single(cleanHSI(r:r+patchSize-1, c:c+patchSize-1, :));

        % Original
        XPatches(:,:,:,idx)   = xp;
        YPatches(:,:,:,idx)   = yp;

        % Flip Left-Right
        XPatches(:,:,:,idx+1) = fliplr(xp);
        YPatches(:,:,:,idx+1) = fliplr(yp);

        % Flip Up-Down
        XPatches(:,:,:,idx+2) = flipud(xp);
        YPatches(:,:,:,idx+2) = flipud(yp);

        % Rotate 90 degrees
        XPatches(:,:,:,idx+3) = rot90(xp);
        YPatches(:,:,:,idx+3) = rot90(yp);

        idx = idx + 4;
    end
end

fprintf('✅ Patches extracted (with augmentation)\n');
fprintf('   Patch size    : %d x %d x %d\n', patchSize, patchSize, B);
fprintf('   Stride        : %d\n', stride);
fprintf('   Base patches  : %d\n', numBase);
fprintf('   After aug (x4): %d patches\n', numTotal);
end