"""Run the public comparison diagnostics on a tiny illustrative fixture."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code.diffusion_guidance import conditional_gaussian_kl, guidance_shift
from code.experiment_protocol import guidance_ablation_settings, partition_overlap
from code.evaluation_metrics import class_conditional_fidelity, classifier_utility


gradient = torch.tensor([[3.0, 4.0]])
variance = torch.tensor([[0.1, 0.3]])
shift = guidance_shift(gradient, variance)
print("conditional KL:", float(conditional_gaussian_kl(shift, variance)))
print("ablation variants:", len(guidance_ablation_settings()))

real = pd.DataFrame({"target": [0, 0, 1, 1] * 20, "amount": [1.0, 1.2, 3.0, 3.2] * 20, "segment": ["a", "b", "a", "b"] * 20})
synthetic = real.sample(frac=1.0, random_state=7).reset_index(drop=True)
print("utility rows:", len(classifier_utility(synthetic, real, real, "target", ["amount", "segment"], ["segment"])))
print("fidelity groups:", len(class_conditional_fidelity(real, synthetic, "target", ["amount"], ["segment"], cap=30)[0]))

membership = pd.DataFrame({
    "split": [1, 1, 2, 2, 1, 1, 2, 2],
    "partition": ["train", "test", "train", "test"] * 2,
    "SK_ID_CURR": [1, 2, 1, 3, 4, 5, 4, 6],
})
print("overlap rows:", len(partition_overlap(membership)))
