# Adapted from Gaze-LLE: Copyright (c) 2024 Fiona Ryan (MIT).
# AGORA modifications: Copyright (c) 2026 CEA (CeCILL 2.1).
# See LICENSE, NOTICE and licenses/GAZELLE-LICENSE.txt.

from abc import ABC, abstractmethod
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms


DINOV2_REVISION = "12592a9bdfea0a6e4ee4767cd5a8d3195c0e3509"
DINOV2_REPOSITORY = f"facebookresearch/dinov2:{DINOV2_REVISION}"


class Backbone(nn.Module, ABC):
    def __init__(self):
        super(Backbone, self).__init__()

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def get_dimension(self):
        pass

    @abstractmethod
    def get_out_size(self, in_size):
        pass

    def get_transform(self):
        pass


class DinoV2Backbone(Backbone):
    def __init__(self, model_name, repo_dir=None, source=None):
        super(DinoV2Backbone, self).__init__()
        self.model_name = model_name
        self.repo_dir = repo_dir or os.environ.get("AGORA_DINOV2_REPO_DIR")
        self.source = source or os.environ.get("AGORA_DINOV2_SOURCE")
        if self.source == "local" and self.repo_dir is None:
            raise ValueError("Local DINOv2 loading requires a repository directory.")
        repo_or_dir = self.repo_dir or DINOV2_REPOSITORY
        hub_kwargs = {"source": self.source or ("local" if self.repo_dir else "github")}
        if hub_kwargs["source"] == "github":
            hub_kwargs.update(trust_repo=True, skip_validation=True)
        print(
            f"Loading DINOv2 backbone {self.model_name} from {repo_or_dir} with torch.hub kwargs {hub_kwargs}",
            flush=True,
        )
        self.model = torch.hub.load(repo_or_dir, self.model_name, **hub_kwargs)
        print(f"Loaded DINOv2 backbone {self.model_name}", flush=True)

    def forward(self, x):
        (b, c, h, w) = x.shape
        (out_h, out_w) = self.get_out_size((h, w))
        x = self.model.forward_features(x)["x_norm_patchtokens"]
        x = x.view(x.size(0), out_h, out_w, -1).permute(0, 3, 1, 2)
        return x

    def get_dimension(self):
        return self.model.embed_dim

    def get_out_size(self, in_size):
        (h, w) = in_size
        return (h // self.model.patch_size, w // self.model.patch_size)

    def get_transform(self, in_size):
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
                transforms.Resize(in_size),
            ]
        )
