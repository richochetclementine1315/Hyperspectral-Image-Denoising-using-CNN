function metrics = evaluateResults(cleanHSI, noisyHSI, denoisedHSI, resultsFolder, bandToShow)
% evaluateResults: Computes PSNR/SSIM and saves visual comparison figures
%   cleanHSI    : H x W x B ground truth
%   noisyHSI    : H x W x B noisy input
%   denoisedHSI : H x W x B CNN output
%   resultsFolder: path to save figures
%   bandToShow  : which band index to visualize (default: middle band)

    if nargin < 5
        bandToShow = round(size(cleanHSI, 3) / 2);
    end
    
    cleanHSI    = double(cleanHSI);
    noisyHSI    = double(noisyHSI);
    denoisedHSI = double(denoisedHSI);
    
    numBands     = size(cleanHSI, 3);
    psnrNoisy    = zeros(numBands, 1);
    psnrDenoised = zeros(numBands, 1);
    ssimNoisy    = zeros(numBands, 1);
    ssimDenoised = zeros(numBands, 1);
    
    fprintf('\n📊 Computing metrics per band...\n');
    for b = 1:numBands
        cb = cleanHSI(:,:,b);
        nb = noisyHSI(:,:,b);
        db = denoisedHSI(:,:,b);
        
        psnrNoisy(b)    = psnr(nb, cb, 1);
        psnrDenoised(b) = psnr(db, cb, 1);
        ssimNoisy(b)    = ssim(nb, cb);
        ssimDenoised(b) = ssim(db, cb);
    end
    
    metrics.psnrNoisy    = psnrNoisy;
    metrics.psnrDenoised = psnrDenoised;
    metrics.ssimNoisy    = ssimNoisy;
    metrics.ssimDenoised = ssimDenoised;
    metrics.meanPSNR_noisy    = mean(psnrNoisy);
    metrics.meanPSNR_denoised = mean(psnrDenoised);
    metrics.meanSSIM_noisy    = mean(ssimNoisy);
    metrics.meanSSIM_denoised = mean(ssimDenoised);
    
    fprintf('\n========== EVALUATION RESULTS ==========\n');
    fprintf('  Mean PSNR  |  Noisy: %6.2f dB  |  Denoised: %6.2f dB  |  Gain: +%.2f dB\n', ...
        metrics.meanPSNR_noisy, metrics.meanPSNR_denoised, ...
        metrics.meanPSNR_denoised - metrics.meanPSNR_noisy);
    fprintf('  Mean SSIM  |  Noisy: %6.4f    |  Denoised: %6.4f\n', ...
        metrics.meanSSIM_noisy, metrics.meanSSIM_denoised);
    fprintf('========================================\n\n');
    
    % ── Figure 1: Visual Comparison ──────────────────────────────────────
    fig1 = figure('Name', 'Denoising Comparison', 'Position', [50 50 1400 450]);
    
    subplot(1,3,1);
    imshow(cleanHSI(:,:,bandToShow), []);
    title(sprintf('Clean (Band %d)', bandToShow), 'FontSize', 13, 'FontWeight', 'bold');
    
    subplot(1,3,2);
    imshow(noisyHSI(:,:,bandToShow), []);
    title(sprintf('Noisy | PSNR: %.2f dB | SSIM: %.4f', ...
        psnrNoisy(bandToShow), ssimNoisy(bandToShow)), 'FontSize', 12);
    
    subplot(1,3,3);
    imshow(denoisedHSI(:,:,bandToShow), []);
    title(sprintf('Denoised | PSNR: %.2f dB | SSIM: %.4f', ...
        psnrDenoised(bandToShow), ssimDenoised(bandToShow)), 'FontSize', 12);
    
    sgtitle('Hyperspectral Image Denoising — CNN Result', 'FontSize', 15);
    
    saveas(fig1, fullfile(resultsFolder, 'comparison_visual.png'));
    fprintf('💾 Saved → results/comparison_visual.png\n');
    
    % ── Figure 2: PSNR per Band ───────────────────────────────────────────
    fig2 = figure('Name', 'PSNR per Band', 'Position', [100 100 900 400]);
    plot(1:numBands, psnrNoisy,    'r--', 'LineWidth', 1.5, 'DisplayName', 'Noisy');
    hold on;
    plot(1:numBands, psnrDenoised, 'b-',  'LineWidth', 2,   'DisplayName', 'Denoised');
    legend('FontSize', 11);
    xlabel('Band Index', 'FontSize', 12);
    ylabel('PSNR (dB)',  'FontSize', 12);
    title('Per-Band PSNR: Noisy vs Denoised', 'FontSize', 13);
    grid on;
    
    saveas(fig2, fullfile(resultsFolder, 'psnr_per_band.png'));
    fprintf('💾 Saved → results/psnr_per_band.png\n');
    
    % ── Figure 3: SSIM per Band ───────────────────────────────────────────
    fig3 = figure('Name', 'SSIM per Band', 'Position', [150 150 900 400]);
    plot(1:numBands, ssimNoisy,    'r--', 'LineWidth', 1.5, 'DisplayName', 'Noisy');
    hold on;
    plot(1:numBands, ssimDenoised, 'b-',  'LineWidth', 2,   'DisplayName', 'Denoised');
    legend('FontSize', 11);
    xlabel('Band Index', 'FontSize', 12);
    ylabel('SSIM',       'FontSize', 12);
    title('Per-Band SSIM: Noisy vs Denoised', 'FontSize', 13);
    grid on;
    
    saveas(fig3, fullfile(resultsFolder, 'ssim_per_band.png'));
    fprintf('💾 Saved → results/ssim_per_band.png\n');
    
    % ── Figure 4: Difference Map ──────────────────────────────────────────
    diffMap = abs(cleanHSI(:,:,bandToShow) - denoisedHSI(:,:,bandToShow));
    fig4 = figure('Name', 'Residual Map', 'Position', [200 200 600 500]);
    imagesc(diffMap); colormap('hot'); colorbar;
    title(sprintf('Absolute Difference Map (Band %d)', bandToShow), 'FontSize', 13);
    axis image off;
    
    saveas(fig4, fullfile(resultsFolder, 'difference_map.png'));
    fprintf('💾 Saved → results/difference_map.png\n');
    
    % Save metrics to file
    metricsPath = fullfile(resultsFolder, 'metrics.mat');
    save(metricsPath, 'metrics');
    fprintf('💾 Saved → results/metrics.mat\n');
end