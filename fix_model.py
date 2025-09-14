import torch

# load the raw checkpoint
checkpoint = torch.load("best_model.pth", map_location="cpu")

# case 1: checkpoint is directly a state_dict
if "state_dict" not in checkpoint:
    state_dict = {k: v for k, v in checkpoint.items() if k not in ["total_ops", "total_params"]}

# case 2: checkpoint has "state_dict" key
else:
    state_dict = {k: v for k, v in checkpoint["state_dict"].items() if k not in ["total_ops", "total_params"]}

# save a clean version
torch.save(state_dict, "best_model_clean.pth")
print("✅ Clean model saved as best_model_clean.pth")