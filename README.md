# DPACNet: A Dual Physics-AI Collaborative Network for Joint Wind Speed and Power Forecasting

This is the official repository for DPACNet.

<h3>
Wuyang Zhang, Hongwei Zhao, Lei Liu, Jiahui Huang, and Bin Li<br>
<em>Sustainable Energy, Grids and Networks</em>, 2026, Article 102649<br>
<a href="https://doi.org/10.1016/j.segan.2026.102649">Paper</a> · <a href="https://www.sciencedirect.com/science/article/pii/S235246772600531X">ScienceDirect</a>
</h3>

## 1. Abstract

Accurate Wind Power Forecasting (WPF) is essential for safe and stable grid operation. Existing end-to-end forecasting models learn a direct mapping from historical observations and meteorological forecasts to future power output, yet often fail to explicitly model the physical causal chain underlying wind power generation. This limits their ability to capture the coherent evolution from large-scale meteorology to local wind fields and ultimately to turbine-level power, thereby constraining refined forecasting performance. To address this, we propose the Dual Physics-AI Collaborative Network (DPACNet), a cascaded dual-branch framework linking turbine-level wind-speed forecasting with power prediction. Following the physical process of wind power generation, DPACNet first forecasts turbine-level wind speed and then converts it into power output. The wind-speed module combines AI-driven learning with Navier–Stokes-inspired dynamics to capture local wind-field evolution, while the power module adopts wind-power-curve mechanisms as its backbone to model the wind-speed–to-power relationship. To improve coordination between the two modules, an end-to-end joint fine-tuning strategy is introduced to reduce error amplification in the cascaded forecasting process. This makes DPACNet the first physical–AI dual-branch collaborative model in WPF that explicitly follows the physical causal chain. Extensive experiments on the real-world SDWPF dataset show that DPACNet outperforms both general-purpose and physics–AI hybrid baselines, reducing wind-speed and power RMSE by up to 35.54% and 38.64%, respectively, thus highlighting its architectural superiority. Moreover, learned fusion weights and spectral-energy analysis provide interpretable evidence of how physical knowledge and AI-driven learning collaborate adaptively.

![DPACNet framework showing two-stage training and joint fine-tuning](assets/dpacnet-framework.jpg)

*The overall framework of Dual Physics-AI Collaborative Network (DPACNet). (a) Two-stage training process; (b) Structures of two collaborative forecasting modules and schematic diagram of the joint fine-tuning strategy.*

## 2. Requirements

Python 3.11 with the PyTorch CUDA 12.8 build.

```text
torch==2.11.0+cu128
numpy==2.3.5
pandas==3.0.3
scikit-learn==1.9.0
```

## 3. Dataset

Download [SDWPF](https://doi.org/10.6084/m9.figshare.24798654) and follow the preprocessing steps described by Zhou et al. in *SDWPF: A Dataset for Spatial Dynamic Wind Power Forecasting over a Large Turbine Array*, *Scientific Data* 11, 649 (2024). [Dataset paper](https://doi.org/10.1038/s41597-024-03427-5)

## 4. Training

- Stage 1: Train the Wind Speed Collaborative Forecasting Module ([WSCFM](WSCFM/)) independently.
- Stage 2: Train the Wind Power Collaborative Forecasting Module ([WPCFM](WPCFM/)) independently.
- Joint fine-tuning: Fine-tune both modules together using the [Joint Fine-Tuning Strategy (JFTS)](Joint_fine-tuning/).

Use the following command to start training.

```bash
python train.py
```

## 5. Wind power forecasting results

Table 2 of the paper reports average SDWPF results for 12 input steps and 6 forecast steps at 10-minute intervals. JFTS stands for Joint Fine-Tuning Strategy.

| Method | MAE (kW) ↓ | MSE (%) ↓ | RMSE (kW) ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| CNN-BiLSTM | 63.1524 | 148.2700 | 120.9306 | 0.8731 |
| Transformer | 99.4455 | 306.1146 | 174.9613 | 0.7381 |
| Autoformer | 70.6943 | 171.4434 | 130.9364 | 0.8533 |
| MICN | 81.6003 | 252.2461 | 158.8226 | 0.7842 |
| WPMamba | 62.8347 | 139.9591 | 118.3043 | 0.8802 |
| WNN | 90.6631 | 241.4252 | 155.3786 | 0.7934 |
| TgDPF | 60.3802 | 143.2193 | 119.6743 | 0.8774 |
| PG-BiLSTM | 61.3663 | 140.8798 | 118.6928 | 0.8794 |
| STV-PGNN | 69.5763 | 193.0599 | 138.9460 | 0.8348 |
| DPACNet without JFTS | 60.6499 | 135.9449 | 116.5954 | 0.8837 |
| **DPACNet with JFTS** | **54.9408** | **115.2668** | **107.3624** | **0.9014** |

## 6. Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{zhang2026dpacnet,
  title   = {{DPACNet}: A Dual Physics-AI Collaborative Network for Joint Wind Speed and Power Forecasting},
  author  = {Zhang, Wuyang and Zhao, Hongwei and Liu, Lei and Huang, Jiahui and Li, Bin},
  journal = {Sustainable Energy, Grids and Networks},
  year    = {2026},
  pages   = {102649},
  doi     = {10.1016/j.segan.2026.102649}
}
```

If you have any problems, contact me via [zhangwuyang@mail.ustc.edu.cn](mailto:zhangwuyang@mail.ustc.edu.cn).
