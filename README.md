# Lowlight 3D Gaussian Splatting (IDEAL)

This repository contains the implementation of **IDEAL**, a robust 3D Gaussian Splatting framework designed specifically for high-fidelity 3D reconstruction in extremely low-light environments. By integrating custom illumination enhancement and robust depth priors, our method effectively recovers scene geometry and texture from dark, noisy inputs.

The core 3DGS implementation is highly optimized and built upon the [gsplat](https://github.com/nerfstudio-project/gsplat) library.
## Dependencies

- PyTorch
- gsplat
- torchvision
- omegaconf
- tqdm
- PyYAML

## Data Preparation

To facilitate easy reproduction, we provide the fully pre-processed datasets. This includes the original extremely dark images, the enhanced images, and the corresponding depth maps. We recommend downloading the prepared dataset directly to avoid configuring multiple complex pre-processing environments.

* Download Dataset: [Pre-processed Dataset](https://drive.google.com/file/d/12ckxwOazXq2tjzlrebdlzZdng74jEtiX/view?usp=sharing)
* Please extract the downloaded archive into the `data/` directory.

### Custom Data Preprocessing (Optional)

If you wish to process your own raw low-light datasets from scratch, please refer to the scripts provided in the `data_preprocessing/` folder. 

**Note:** The data preprocessing pipeline involves models that require different environments from the main `gsplat` environment. Please manage your conda environments accordingly.

1. **Low-Light Enhancement:** We use a custom fine-tuned Zero-DCE++ model to enhance the raw dark images. 
   * The code and pre-trained weights are located in `data_preprocessing/light/`.
   * You can find our [fine-tuned weights](https://drive.google.com/file/d/1pbww8n_lCZ37n3aikzPAaYsLiDLKNjU4/view?usp=sharing), the model definition (`model.py`), and the execution script (`run_data.py`) in this directory.
2. **Depth Estimation:** We extract depth priors from the *enhanced* images using the Depth Anything V3 model.
   * Specifically, we use the `Depth Anything 3: DA3NESTED-GIANT-LARGE` variant. Please refer to their official repository for specific environment and inference details.

---
## Installation

```
conda env create -f environment.yml
conda activate gsplat
```

## Project Structure

```
IDEAL/
├── config/             # Training configs (YAML)
├── data/
├── data_preprocessing/
│   ├── depth/
│   ├── light/
├── core/
│   ├── data/           # Dataset loaders (Blender format)
│   ├── libs/           # Utilities (SSIM, config, etc.)
│   └── model/          # 3DGS model
├── train.py            # Training + validation + test rendering
├── eval.py             # Load checkpoint and render test set
└── outputs/            # Training outputs
```

## Training

```bash
python train.py -c config/cupcake.yaml
```

Outputs are saved to `outputs/<experiment>/<timestamp>/`:
- `latest.pt` — model checkpoint
- `config.yaml` — copy of training config
- `examples/` — validation render grids (`val_step*.jpg`) and augmented training samples (`train_aug.jpg`)
- `test/` — rendered test images

## Evaluation (Render Only)

Load a checkpoint and render the test set (no metrics, no GT images needed):

```bash
python eval.py -w outputs/.../latest.pt
```

Config is automatically loaded from the checkpoint directory. Rendered images are saved to `{checkpoint_dir}/test/`.








