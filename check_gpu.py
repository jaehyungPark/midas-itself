import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import torch, torchvision

print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("torchvision:", torchvision.__version__)

print("cuda available:", torch.cuda.is_available())
print("visible device_count:", torch.cuda.device_count())

if torch.cuda.is_available():
    i = torch.cuda.current_device()
    print("current:", i, "name:", torch.cuda.get_device_name(i),
          "capability:", torch.cuda.get_device_capability(i))
    x = torch.randn(1, 3, 224, 224, device='cuda')
    print("tensor ok:", x.device)