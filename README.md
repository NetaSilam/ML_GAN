# GAN-Based Flower Image Generator with DCGAN Architecture

## Overview
This project implements a **Deep Convolutional Generative Adversarial Network (DCGAN)**  
to generate realistic **flower images** from random noise vectors.

Key highlights:
- Trained on the **Flowers102 dataset** (Oxford)
- Uses a **standard DCGAN architecture** with ReLU/Tanh and ConvTranspose2d layers
- Includes **latent space interpolation visualization**
- Optimized data preprocessing and normalization for stable GAN training

Originally developed as part of a deep learning assignment, the project was extended  
to evaluate model stability, convergence, and generative diversity.

---

## Features
- **Data preprocessing**:
  - Resize to 64×64 pixels
  - Center crop
  - Normalization to `[-1, 1]` for `Tanh` output compatibility
- **Generator architecture**:
  - Input: latent vector of size 100
  - `ConvTranspose2d` layers to upsample to 64×64
  - `BatchNorm2d` for training stability
  - `ReLU` activations (hidden layers)
  - `Tanh` activation (final output)
- **Discriminator architecture**:
  - Input: 64×64 RGB image
  - `Conv2d` layers for downsampling
  - `BatchNorm2d` and `LeakyReLU`
  - `Sigmoid` for binary classification (real/fake)
- **Training procedure**:
  - Alternating updates to generator and discriminator
  - Uses `BCELoss` and `Adam` optimizer (lr = 0.0002, β1 = 0.5)
  - Tracks loss curves for both networks
- **Latent space interpolation**:
  - Generates smooth transitions between two noise vectors
  - Highlights structure and continuity of learned latent space

---

## How It Works
1. **Data Loading & Preprocessing**  
   - Loads Flowers102 dataset  
   - Applies resizing, cropping, normalization  
   - Converts to PyTorch tensors

2. **Model Initialization**  
   - Instantiates Generator and Discriminator  
   - Applies custom weight initialization

3. **Training Loop**  
   - For each batch:
     - Train discriminator on real and fake images
     - Train generator to fool the discriminator
   - Record and plot loss values

4. **Evaluation & Visualization**  
   - Generate flower images from random latent vectors  
   - Visualize latent space interpolation  
   - Assess visual realism and diversity

---

## Results

- **Visual quality**: Generated images resemble real flowers with clear colors and textures  
- **Diversity**: Model produces varied outputs with different shapes and hues  
- **Latent space structure**: Smooth interpolations suggest meaningful encoding  
- **Convergence**: Discriminator loss stabilizes; generator loss fluctuates then plateaus

---

## Hyperparameters

| Parameter       | Value    |
|----------------|----------|
| Latent Dim     | 100      |
| Image Size     | 64×64    |
| Batch Size     | 64       |
| Epochs         | 100      |
| Learning Rate  | 0.0002   |
| Optimizer      | Adam (β1 = 0.5) |

