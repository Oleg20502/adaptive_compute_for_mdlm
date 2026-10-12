import os

import torch


os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
torch.set_num_threads(1)
