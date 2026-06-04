import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.device_count())
"""
Got - so all good
True
NVIDIA GeForce RTX 3060
1
"""