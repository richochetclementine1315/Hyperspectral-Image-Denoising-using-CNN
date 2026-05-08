function layers = buildCNN(patchSize, numBands)

numFilters = 32;   % was 64 → reduce to 32 (less overfitting on small data)
filterSize = 3;
numDepth   = 7;    % was 10 → reduce to 7

layers = [
    imageInputLayer([patchSize patchSize numBands], ...
    'Name', 'input', 'Normalization', 'none')

    convolution2dLayer(filterSize, numFilters, ...
    'Padding', 'same', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    ];

for i = 2:(numDepth - 1)
    layers = [layers
        convolution2dLayer(filterSize, numFilters, ...
        'Padding', 'same', 'Name', sprintf('conv%d', i))
        batchNormalizationLayer('Name', sprintf('bn%d', i))
        reluLayer('Name', sprintf('relu%d', i))
        ];
end

layers = [layers
    convolution2dLayer(filterSize, numBands, ...
    'Padding', 'same', 'Name', 'convFinal')
    regressionLayer('Name', 'output')
    ];

fprintf('✅ CNN architecture built\n');
fprintf('   Input  : %d x %d x %d\n', patchSize, patchSize, numBands);
fprintf('   Depth  : %d conv layers\n', numDepth);
fprintf('   Filters: %d\n', numFilters);
end