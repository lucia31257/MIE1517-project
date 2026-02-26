import torch

# Load the weights file
state_dict = torch.load('weights/superpoint_v6_from_tf.pth', map_location='cpu')

print("=== WEIGHTS FILE KEYS ===")
for k in state_dict.keys():
    print(k)