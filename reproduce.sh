#!/bin/bash
# reproduce.sh
echo "Preparing data..."
python scripts/prepare_data.py

echo "Running CIFAR-100 Main Experiment (Manifold+EWC lambda=50000)..."
python scripts/train.py --continual --datasets cifar100_task0 cifar100_task1 cifar100_task2 cifar100_task3 cifar100_task4 --method manifold_ewc --ewc-lambda 50000 --batch-size 64 --epochs 20 --hidden-dim 1024 --lr 1e-3 --seed 42

echo "Running Baseline (AdamW)..."
python scripts/train.py --continual --datasets cifar100_task0 cifar100_task1 cifar100_task2 cifar100_task3 cifar100_task4 --method adamw --batch-size 64 --epochs 20 --hidden-dim 1024 --lr 1e-3 --seed 42

echo "Generating Figures..."
python scripts/report.py
echo "Done! Check outputs/figures/"