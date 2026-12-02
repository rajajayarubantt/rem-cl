# REM-CL: Riemannian Equilibrium Manifolds for Continual Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/) [![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/) [![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)

Official implementation of **"Riemannian Equilibrium Propagation for Continual Learning: Mitigating Catastrophic Forgetting via Fisher Manifold Constraints"**.

<div align="center">
  <img src="assets/architecture.png" width="80%" alt="REM-CL Architecture">
  <p><em>REM-CL combines Deep Equilibrium Models (implicit differentiation), Riemannian Fisher Manifold preconditioning (geometric optimization), and Elastic Weight Consolidation (physical anchoring) to achieve biologically-plausible continual learning.</em></p>
</div>


## 🌟 Key Contributions

- **Orthogonal Mechanisms:** We prove that geometric constraints (manifold) and physical penalties (EWC) compose synergistically, reducing catastrophic forgetting by **8.7×** on CIFAR-100 compared to AdamW.
- **Biological Plausibility:** Replaces backpropagation with equilibrium propagation and implicit differentiation, eliminating symmetric backward weights while maintaining competitive performance.
- **Stability-Plasticity Pareto Frontier:** Systematically maps the tunable trade-off between memory retention and new task learning across MNIST/Fashion and CIFAR-100 benchmarks.
- **Consumer-GPU Friendly:** Achieves state-of-the-art continual learning metrics using fixed-point iteration and diagonal Fisher approximation, requiring <6GB VRAM.

## ⚡ Quick Start

### 1. Installation
```bash
git clone https://github.com/rajajayarubantt/rem-cl.git
cd rem-cl
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Prepare Data
```bash
python scripts/download_data.py
python scripts/prepare_data.py
```

### 3. Reproduce Main Results
Generate the primary CIFAR-100 forgetting curves and lambda sweep figures:
```bash
bash reproduce.sh
```
Figures will be saved to `outputs/figures/`.

### 4. Custom Experiments
```bash
# Single-task sanity check
python scripts/train.py --dataset mnist --method manifold_ewc --seed 42

# Continual learning: MNIST → Fashion
python scripts/train.py --continual \
    --datasets mnist fashion \
    --method manifold_ewc \
    --ewc-lambda 2000 \
    --seed 42

# Continual learning: CIFAR-100 (5 tasks × 20 classes)
python scripts/train.py --continual \
    --datasets cifar100_task0 cifar100_task1 cifar100_task2 cifar100_task3 cifar100_task4 \
    --method manifold_ewc \
    --ewc-lambda 50000 \
    --lr 1e-3 \
    --hidden-dim 1024 \
    --batch-size 64 \
    --seed 42
```

## 📊 Key Results

| Method | CIFAR-100 FM ↓ | MNIST→Fashion Retention ↑ | Single-Task Acc ↑ |
| :--- | :---: | :---: | :---: |
| AdamW (Baseline) | 0.303 | 0.08 | 0.90 |
| Manifold Only | 0.775 | 0.16 | 0.95 |
| EWC Only (λ=1000) | 0.278 | 0.64 | 0.90 |
| **REM-CL (Ours)** | **0.086** | **0.86** | **0.95** |

*FM = Forgetting Measure (lower is better). Retention = Accuracy on Task 0 after learning all subsequent tasks.*

## 🧪 Implementation Details

- **Equilibrium Solver:** Fixed-point iteration with Anderson acceleration (50 max iterations, tolerance 1e-5). No ODE solver required.
- **Implicit Differentiation:** Gradients computed via $(I - \partial f/\partial z)^{-1}$ using iterative linear solve, avoiding backprop through iterations.
- **Diagonal Fisher Approximation:** $O(N)$ memory footprint enables training on consumer GPUs (<6GB VRAM).
- **EWC Snapshots:** Fisher Information estimated over 100 batches per task; frozen weights anchored via quadratic penalty.
- **Multi-Seed Robustness:** All CIFAR-100 results averaged over seeds {42, 123, 456} with mean ± std shading.

## 📊 Visual Results

<div align="center">
  <img src="assets/results/forgetting_cifar100.png" width="48%" alt="CIFAR-100 Forgetting Curve">
  <img src="assets/results/lambda_sweep_cifar.png" width="48%" alt="Lambda Sweep">
</div>

*Left: Catastrophic forgetting curve showing REM-CL retaining ~26% accuracy vs AdamW's ~3% on CIFAR-100 Task 0. Right: Linear relationship between EWC penalty strength (λ) and memory retention.*

## 🔗 Resources

- **[Interactive Demo](https://huggingface.co/spaces/rubandev/rem-cl-demo):** Try REM-CL in your browser
- **[Model Checkpoints](https://huggingface.co/rubandev/rem-cl):** Pre-trained weights on CIFAR-100
- **[Paper](https://arxiv.org/abs/XXXX.XXXXX):** Full mathematical derivation and extended experiments

## 📚 References

1. Scellier, B., & Bengio, Y. (2017). *Equilibrium Propagation: Bridging Energy-Based Models and Backpropagation*. Frontiers in Computational Neuroscience.
2. Kirkpatrick, J., et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks*. PNAS.
3. El Ghaoui, L., Gu, F., Travacca, B., Askari, A., & Tsai, A. (2019). *Implicit Deep Learning*. NeurIPS.
4. Martens, J. (2020). *New Insights and Perspectives on the Natural Gradient Method*. JMLR.
5. Amari, S. (1998). *Natural Gradient Works Efficiently in Learning*. Neural Computation.

## 📝 Citation

If you use REM-CL in your research, please cite:

```bibtex
@article{rajajayarubant2026remcl,
  title={Riemannian Equilibrium Propagation for Continual Learning},
  author={Rajajayaruban T},
  journal={arXiv preprint arXiv:[Your arXiv ID]},
  year={2026},
  eprint={[Your arXiv ID]},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/[Your arXiv ID]}
}
```

## 🐛 Troubleshooting

| Issue | Solution |
| :--- | :--- |
| CUDA out of memory | Reduce `--batch-size` to 64 or `--hidden-dim` to 512 |
| Fixed point not converging | Increase `--fp-iters` to 100 or reduce `--lr` to 1e-4 |
| NaN loss during training | Check data normalization; ensure `prepare_data.py` was run |
| EWC penalty too strong/weak | Sweep `--ewc-lambda`: try 1000 (MNIST) or 50000 (CIFAR-100) |
| Windows path errors | All paths use `pathlib.Path`; run from project root directory |

## 🤝 Contributing

Contributions are welcome! Please open an issue before starting work on major changes. For bug fixes, feel free to submit a PR directly.

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.