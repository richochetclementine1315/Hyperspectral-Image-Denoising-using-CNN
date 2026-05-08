%% =========================================================
%  MAIN.m — Hyperspectral Image Denoising with CNN
%  Run this file from the project root folder:
%      HSI_Denoising_CNN/
%  =========================================================

clc; clear; close all;

%% ── 0. Setup Paths ───────────────────────────────────────
projectRoot = fileparts(fileparts(mfilename('fullpath')));
% If running manually, set projectRoot to your project folder:
% projectRoot = 'C:/HSI_Denoising_CNN';

dataFolder    = fullfile(projectRoot, 'data');
modelsFolder  = fullfile(projectRoot, 'models');
resultsFolder = fullfile(projectRoot, 'results');
scriptsFolder = fullfile(projectRoot, 'scripts');

addpath(scriptsFolder);   % so MATLAB can find all .m files

fprintf('==============================================\n');
fprintf('  HSI Denoising with CNN — Starting Pipeline\n');
fprintf('==============================================\n\n');

%% ── 1. Load Data ─────────────────────────────────────────
[cleanHSI, info] = loadData(dataFolder);
% cleanHSI: 145 x 145 x 200  (Indian Pines corrected)

%% ── 2. Add Noise ─────────────────────────────────────────
sigma    = 0.05;   % 5% Gaussian noise — try 0.03, 0.05, 0.07
noisyHSI = addNoise(cleanHSI, sigma);

%% ── 3. Extract Patches ───────────────────────────────────
patchSize = 32;   % 32x32 spatial patches (fits Indian Pines 145x145)
stride    = 16;   % 50% overlap

[XAll, YAll] = extractPatches(noisyHSI, cleanHSI, patchSize, stride);
% XAll: 32 x 32 x 200 x N  (noisy)
% YAll: 32 x 32 x 200 x N  (clean)

%% ── 4. Train / Validation Split (80/20) ─────────────────
numPatches = size(XAll, 4);
rng(42);   % for reproducibility
idx        = randperm(numPatches);
splitPoint = round(0.8 * numPatches);

XTr  = XAll(:,:,:, idx(1:splitPoint));
YTr  = YAll(:,:,:, idx(1:splitPoint));
XVal = XAll(:,:,:, idx(splitPoint+1:end));
YVal = YAll(:,:,:, idx(splitPoint+1:end));

fprintf('\n✅ Split complete | Train: %d | Val: %d\n', size(XTr,4), size(XVal,4));

%% ── 5. Build CNN ─────────────────────────────────────────
numBands = info.bands;   % 200 for Indian Pines corrected
layers   = buildCNN(patchSize, numBands);

% Optional: view network diagram
% analyzeNetwork(layers);

%% ── 6. Train Model ───────────────────────────────────────
net = trainModel(XTr, YTr, XVal, YVal, layers, modelsFolder);

%% ── 7. Denoise Full Image ────────────────────────────────
denoisedHSI = denoiseImage(net, noisyHSI, patchSize, stride);

%% ── 8. Evaluate & Save Results ──────────────────────────
bandToShow = 100;   % which band to display (1 to 200)
metrics    = evaluateResults(cleanHSI, noisyHSI, denoisedHSI, resultsFolder, bandToShow);

%% ── 9. Done ──────────────────────────────────────────────
fprintf('\n==============================================\n');
fprintf('  PIPELINE COMPLETE\n');
fprintf('  Results saved in: %s\n', resultsFolder);
fprintf('  Model saved in  : %s\n', modelsFolder);
fprintf('==============================================\n');