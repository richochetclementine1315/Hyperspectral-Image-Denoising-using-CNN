function [cleanHSI, info] = loadData(dataFolder)
% loadData: Loads Indian Pines corrected hyperspectral cube
%   cleanHSI : H x W x B double, normalized to [0,1]
%   info     : struct with metadata

filepath = fullfile(dataFolder, 'Indian_pines_corrected.mat');

if ~isfile(filepath)
    error('File not found: %s\nPlease download indian_pines_corrected.mat and place it in the data/ folder.', filepath);
end

raw = load(filepath);
fields = fieldnames(raw);

% Indian Pines corrected variable is usually 'indian_pines_corrected'
% Auto-detect the hyperspectral cube (largest 3D array)
cubeField = '';
maxElements = 0;
for i = 1:length(fields)
    var = raw.(fields{i});
    if ndims(var) == 3 && numel(var) > maxElements
        maxElements = numel(var);
        cubeField = fields{i};
    end
end

if isempty(cubeField)
    error('No 3D hyperspectral cube found in the .mat file.');
end

cube = double(raw.(cubeField));   % H x W x B

% Normalize to [0, 1]
minVal = min(cube(:));
maxVal = max(cube(:));
cleanHSI = (cube - minVal) / (maxVal - minVal);

[H, W, B] = size(cleanHSI);
info.height    = H;
info.width     = W;
info.bands     = B;
info.fieldName = cubeField;
info.origMin   = minVal;
info.origMax   = maxVal;

fprintf('✅ Loaded: %s\n', cubeField);
fprintf('   Size  : %d x %d x %d (H x W x Bands)\n', H, W, B);
fprintf('   Range : [%.4f, %.4f] (after normalization)\n', min(cleanHSI(:)), max(cleanHSI(:)));
end