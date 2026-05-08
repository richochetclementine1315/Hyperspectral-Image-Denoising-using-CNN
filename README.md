<div align="center">
  
  # Hyperspectral Image Denoising Using CNN



![MATLAB](https://img.shields.io/badge/MATLAB-R2021b%2B-orange?style=for-the-badge&logo=mathworks&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-DnCNN-blue?style=for-the-badge&logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Indian%20Pines-green?style=for-the-badge&logo=satellite&logoColor=white)
![Bands](https://img.shields.io/badge/Spectral%20Bands-200-purple?style=for-the-badge)
![PSNR](https://img.shields.io/badge/PSNR%20Gain-%2B7.97%20dB-brightgreen?style=for-the-badge)
![SSIM](https://img.shields.io/badge/SSIM-0.91-brightgreen?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

<br/>

> **A deep learning pipeline for removing Gaussian noise from hyperspectral remote sensing imagery using a DnCNN-style Convolutional Neural Network, implemented entirely in MATLAB.**

<br/>

| Metric | Noisy Input | CNN Denoised | Improvement |
|--------|------------|--------------|-------------|
| **PSNR (Band 100)** | 26.05 dB | 34.02 dB | **+7.97 dB ✅** |
| **SSIM (Band 100)** | 0.3298 | 0.9104 | **+0.5806 ✅** |
| **Mean PSNR (all bands)** | ~26.5 dB | ~37+ dB | **Significant gain** |
| **Mean SSIM (all bands)** | ~0.45 | ~0.88 | **Near-perfect structure** |

</div>

---

## 📸 Results

### Visual Comparison — Band 100

> Clean original (left) → Heavily noisy input (center) → CNN denoised output (right)

![Comparison Visual](results/comparison_visual.png)

The CNN successfully recovers fine agricultural field boundaries, road structures, and spatial texture from a heavily corrupted image (σ = 0.05 Gaussian noise).

---

### Per-Band PSNR

![PSNR per Band](results/psnr_per_band.png)

The blue denoised curve consistently dominates the red noisy baseline across all 200 spectral bands. Notable peaks in bands 60, 80, and 100–110 correspond to spectral regions with high signal content where the CNN performs best.

---

### Per-Band SSIM

![SSIM per Band](results/ssim_per_band.png)

SSIM improves from an average of ~0.45 (noisy) to ~0.88 (denoised) across all bands — indicating excellent structural recovery. The drops at bands ~60 and ~90 correspond to water absorption bands with naturally lower signal-to-noise ratio.

---

### Absolute Difference Map — Band 100

![Difference Map](results/difference_map.png)

The difference map (|clean − denoised|) is predominantly dark red (low error ~0.01–0.03), confirming the CNN accurately reconstructs most of the image. Slight residual error appears along high-contrast edges (roads, field boundaries) — a known characteristic of CNN denoisers.

---

## 🧠 Method Overview

```
Noisy HSI Input (145×145×200)
        │
        ▼
  ┌─────────────┐
  │ Patch       │  32×32 overlapping tiles, stride=16
  │ Extraction  │  + 4× augmentation (flip LR/UD, rot90)
  └──────┬──────┘
         │  256 patches → 205 train / 51 val
         ▼
  ┌─────────────────────────────┐
  │   DnCNN Architecture        │
  │                             │
  │  Input: 32×32×200           │
  │  Conv(3×3, 32) + ReLU       │
  │  [Conv + BN + ReLU] × 5     │
  │  Conv(3×3, 200)             │
  │  Output: 32×32×200          │
  └──────┬──────────────────────┘
         │  Adam optimizer, 150 epochs
         ▼
  ┌─────────────┐
  │ Overlapping │  Tile-based inference with
  │  Inference  │  averaging for full image
  └──────┬──────┘
         ▼
  Denoised HSI Output (145×145×200)
```

---

## 📁 Project Structure

```
HSI_Denoising_CNN/
│
├── 📂 data/
│   └── indian_pines_corrected.mat     # Input hyperspectral cube (145×145×200)
│
├── 📂 models/
│   └── hsi_dncnn_model.mat            # Saved trained CNN weights
│
├── 📂 results/
│   ├── comparison_visual.png          # Clean vs Noisy vs Denoised
│   ├── psnr_per_band.png              # Per-band PSNR plot
│   ├── ssim_per_band.png              # Per-band SSIM plot
│   ├── difference_map.png             # Absolute error heatmap
│   └── metrics.mat                    # All numerical results
│
└── 📂 scripts/
    ├── main.m                         # ⭐ Master script — run this
    ├── loadData.m                     # Load & normalize HSI cube
    ├── addNoise.m                     # Add synthetic Gaussian noise
    ├── extractPatches.m               # Patch extraction + augmentation
    ├── buildCNN.m                     # DnCNN architecture definition
    ├── trainModel.m                   # Training configuration & loop
    ├── denoiseImage.m                 # Tile-based inference
    └── evaluateResults.m              # PSNR, SSIM, figures, saving
```

---

## 🔁 Pipeline Architecture (Mermaid)

```mermaid
flowchart TD
    A[📥 Load Indian Pines\n145×145×200 HSI] --> B[➕ Add Gaussian Noise\nσ = 0.05]
    B --> C[🔲 Extract Patches\n32×32, stride=16]
    C --> D[🔄 Augmentation\nFlip LR/UD + Rot90 → ×4]
    D --> E[✂️ Train/Val Split\n80% / 20%]
    E --> F[🧱 Build DnCNN\n7 layers, 32 filters]
    F --> G[🚀 Train CNN\nAdam, 150 epochs, LR=1e-3]
    G --> H[🔍 Tile-based Inference\nOverlapping prediction + averaging]
    H --> I[📊 Evaluate\nPSNR & SSIM per band]
    I --> J[💾 Save Results\nFigures + metrics.mat]

    style A fill:#1a1a2e,color:#eee,stroke:#4fc3f7
    style G fill:#0d3b66,color:#eee,stroke:#4fc3f7
    style J fill:#1b4332,color:#eee,stroke:#52b788
```

---

## 🚀 Getting Started

### Prerequisites

| Requirement | Version |
|---|---|
| MATLAB | R2021b or later |
| Deep Learning Toolbox | Required |
| Image Processing Toolbox | Required |
| GPU (optional) | CUDA-compatible, speeds up 10–20× |

Check installed toolboxes:
```matlab
ver
```

### Dataset Download

Download the **Indian Pines Corrected** dataset from the [Purdue University MultiSpec site](https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html) or the [IEEE GRSS Data Fusion Contest page](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes).

Place the file at:
```
HSI_Denoising_CNN/data/indian_pines_corrected.mat
```

### Installation & Run

```matlab
% 1. Open MATLAB and set current folder to project root
cd('C:/HSI_Denoising_CNN')

% 2. Add scripts to path
addpath('scripts')

% 3. Run the full pipeline
run('scripts/main.m')
```

That's it. The pipeline will automatically load data, train, evaluate, and save all results.

---

## 🏗️ CNN Architecture Detail

The network follows the **DnCNN (Beyond a Gaussian Denoiser)** design by Zhang et al. (2017), adapted for hyperspectral data with 200-band input/output channels.

```matlab
layers = [
    % Input: 32×32×200 HSI patch
    imageInputLayer([32 32 200], 'Normalization', 'none')

    % Layer 1: Conv + ReLU (no BN — preserves low-level features)
    convolution2dLayer(3, 32, 'Padding', 'same')
    reluLayer()

    % Layers 2–6: Conv + BatchNorm + ReLU (×5)
    % BatchNorm accelerates training and reduces internal covariate shift
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer()
    reluLayer()
    % ... repeated 5 times

    % Final layer: Conv projects back to 200 bands
    convolution2dLayer(3, 200, 'Padding', 'same')
    regressionLayer()   % MSE loss
];
```

| Layer | Type | Output Size | Parameters |
|---|---|---|---|
| 1 | Conv 3×3 + ReLU | 32×32×32 | 57,632 |
| 2–6 | Conv + BN + ReLU | 32×32×32 | ~9,248 each |
| 7 | Conv 3×3 | 32×32×200 | 57,800 |
| — | **Total** | — | **~173K** |

---

## ⚙️ Training Configuration

```matlab
options = trainingOptions('adam', ...
    'MaxEpochs',            150, ...
    'MiniBatchSize',        16,  ...
    'InitialLearnRate',     1e-3, ...
    'LearnRateSchedule',    'piecewise', ...
    'LearnRateDropFactor',  0.5, ...
    'LearnRateDropPeriod',  50, ...     % halve LR at epoch 50 and 100
    'L2Regularization',     1e-4, ...
    'ValidationFrequency',  30, ...
    'Shuffle',              'every-epoch', ...
    'ExecutionEnvironment', 'auto');    % GPU if available
```

---

## 📊 Data Augmentation Strategy

To overcome the small spatial size of Indian Pines (145×145), each extracted patch is augmented 4× before training:

```matlab
% For each raw patch:
XPatches(:,:,:, idx)   = xp;           % Original
XPatches(:,:,:, idx+1) = fliplr(xp);  % Mirror left-right
XPatches(:,:,:, idx+2) = flipud(xp);  % Mirror up-down
XPatches(:,:,:, idx+3) = rot90(xp);   % Rotate 90°
```

| Configuration | Value |
|---|---|
| Patch size | 32 × 32 |
| Stride | 16 pixels |
| Base patches | 64 |
| After augmentation | 256 |
| Train split | 205 (80%) |
| Validation split | 51 (20%) |

---

## 📈 Inference Strategy

To denoise the full 145×145 image, we use **overlapping tile averaging** to eliminate block artifacts at patch boundaries:

```matlab
% Each tile is predicted independently
tilePred = predict(net, tile);

% Overlapping predictions are summed and then averaged
accumulator(r:rEnd, c:cEnd, :) += tilePred;
countMap(r:rEnd, c:cEnd)       += 1;

% Final output: average of all overlapping predictions
denoisedHSI = accumulator ./ countMap;
```

This produces smooth, artifact-free denoised images even at patch borders.

---

## 📐 Evaluation Metrics

### PSNR (Peak Signal-to-Noise Ratio)
Measures pixel-level accuracy. Higher is better. Formula:

```
PSNR = 10 · log₁₀(MAX² / MSE)
```
where MAX = 1.0 (normalized images) and MSE is mean squared error between clean and denoised.

### SSIM (Structural Similarity Index)
Measures perceptual quality (luminance, contrast, structure). Range: [0, 1]. Closer to 1 is better.

Both metrics are computed **per spectral band** and averaged across all 200 bands for a holistic evaluation.

---

## 🔬 Dataset Information

| Property | Value |
|---|---|
| **Name** | Indian Pines (Corrected) |
| **Sensor** | AVIRIS airborne sensor |
| **Location** | Northwestern Indiana, USA |
| **Spatial Size** | 145 × 145 pixels |
| **Spectral Bands** | 200 (after removing water absorption bands) |
| **Spectral Range** | 400 – 2500 nm |
| **Scene Content** | Agricultural fields, forest, roads, buildings |
| **Use Case** | Benchmark for HSI classification & denoising |

---

## 🧪 Noise Model

Synthetic **additive white Gaussian noise (AWGN)** is added to simulate real sensor degradation:

```matlab
noisyHSI = cleanHSI + sigma * randn(size(cleanHSI));
noisyHSI = max(0, min(1, noisyHSI));   % clip to [0, 1]
```

| Parameter | Value |
|---|---|
| Noise type | Additive White Gaussian (AWGN) |
| Sigma (σ) | 0.05 (5% of full scale) |
| Applied to | All 200 bands independently |
| Resulting PSNR | ~26.5 dB (a heavily degraded image) |

---

## 💡 Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Architecture | DnCNN-style | Proven state-of-the-art for image denoising |
| Input/Output channels | 200 (all bands) | Learn cross-band spectral correlations |
| Patch size | 32×32 | Balances context vs. memory on CPU |
| Augmentation | 4× flip/rotate | Compensates for small dataset (145×145) |
| Inference | Overlapping tiles | Eliminates border artifacts |
| Loss function | MSE (regressionLayer) | Standard for pixel-level reconstruction |
| Optimizer | Adam | Fast convergence, adaptive learning rate |

---

## 🔮 Future Improvements

- [ ] **3D CNN** — exploit spectral correlations across bands with 3D convolutions
- [ ] **Residual learning** — predict noise map instead of clean image (faster convergence)
- [ ] **Mixed noise** — train on Gaussian + stripe + impulse noise simultaneously
- [ ] **Larger dataset** — combine CAVE (31 bands) + Houston 2013 + Pavia University
- [ ] **Transfer learning** — pre-train on RGB images, fine-tune on HSI
- [ ] **GPU training** — reduce training time from ~20 min to ~1 min
- [ ] **Blind denoising** — train on multiple σ values for unknown noise levels

---

## 📚 References

1. **Zhang, K., Zuo, W., Chen, Y., Meng, D., & Zhang, L.** (2017). *Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising*. IEEE Transactions on Image Processing.

2. **Biehl, M.** Indian Pines Dataset. Purdue University MultiSpec Research Group.

3. **Landgrebe, D.** (2003). *Signal Theory Methods in Multispectral Remote Sensing*. John Wiley & Sons.

4. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P.** (2004). *Image quality assessment: from error visibility to structural similarity*. IEEE Transactions on Image Processing.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ in MATLAB | Deep Learning Toolbox | Indian Pines Dataset**

*If this project helped you, consider giving it a ⭐ on GitHub!*

</div>
