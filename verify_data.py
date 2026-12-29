"""Check that rebuilt data matches the data used in the 5-seed runs.

Evaluates the saved seed-1 RoLA-Net checkpoint on every test condition and
compares with per_seed_results.json.  Run from the code folder.
"""
import json

import torch

from hybrid_model_cbn import HybridAMCNet

CKPT = "multiseed_results_run1/checkpoints/hybrid_cbn_final_seed1.pt"
ref = json.load(open("multiseed_results_run1/per_seed_results.json"))["1"]["rolanet"]["shift"]
shifted = torch.load("shifted_test_sets.pt", weights_only=False)
y = shifted["y_test"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridAMCNet(num_classes=11, stem_channels=32)
model.load_state_dict(torch.load(CKPT, weights_only=True, map_location="cpu"))
model.to(device).eval()

print("device:", device)
all_match = True
with torch.no_grad():
    for name, X in shifted["conditions"].items():
        pred = torch.cat([model(b.to(device)).argmax(1).cpu() for b in X.split(256)])
        acc = 100.0 * (pred == y).float().mean().item()
        ok = abs(acc - ref[name]) < 0.05
        all_match &= ok
        print(f"{name:12s} now {acc:6.2f}   before {ref[name]:6.2f}   {'ok' if ok else 'DIFFERENT'}")

print("\nMATCH: safe to run the ablation." if all_match
      else "\nMISMATCH: do not run the ablation yet. Send this output.")
