
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import wide_resnet50_2
from torchvision.transforms import functional as TF
from PIL import Image
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "patchcore"
    / "assembly_kit_checker_memory_bank.pt"
)

BACKBONE_PATH = (
    PROJECT_ROOT
    / "models"
    / "patchcore"
    / "patchcore_backbone_state_dict.pt"
)


# --------------------------------------------------
# PATCHCORE BACKBONE
# --------------------------------------------------

class PatchCoreBackbone(nn.Module):

    def __init__(self):
        super().__init__()

        backbone = wide_resnet50_2(weights=None)

        self.feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1
        )

        self.feature_layers = nn.ModuleDict({
            "layer2": backbone.layer2,
            "layer3": backbone.layer3
        })

    def forward(self, x):

        x = self.feature_extractor(x)

        layer2 = self.feature_layers["layer2"](x)
        layer3 = self.feature_layers["layer3"](layer2)

        return {
            "layer2": layer2,
            "layer3": layer3
        }


# --------------------------------------------------
# PATCHCORE SERVICE
# --------------------------------------------------

class PatchCoreService:

    def __init__(self):

        self.device = torch.device("cpu")

        # Load backbone architecture
        self.model = PatchCoreBackbone().to(self.device)

        # Load trained backbone weights
        state_dict = torch.load(
            BACKBONE_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        # Load normal memory banks
        self.memory_banks = torch.load(
            MEMORY_BANK_PATH,
            map_location=self.device,
            weights_only=False
        )

        self.memory_banks = {
            category: bank.float()
            for category, bank in self.memory_banks.items()
        }

        print("PatchCore model and memory banks loaded!")

        for category, bank in self.memory_banks.items():
            print(category, bank.shape)

    # --------------------------------------------------
    # GET MEMORY BANK
    # --------------------------------------------------

    def get_memory_bank(self, category):

        if category not in self.memory_banks:
            raise ValueError(
                f"Unsupported category: {category}"
            )

        return self.memory_banks[category]

    # --------------------------------------------------
    # IMAGE PREPROCESSING
    # --------------------------------------------------

    def preprocess_image(self, image_path):

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        scale = min(
            256 / width,
            256 / height
        )

        new_width = round(width * scale)
        new_height = round(height * scale)

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        canvas = Image.new(
            "RGB",
            (256, 256),
            (0, 0, 0)
        )

        canvas.paste(
            image,
            (
                (256 - new_width) // 2,
                (256 - new_height) // 2
            )
        )

        tensor = TF.to_tensor(canvas)

        tensor = TF.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        return tensor

    # --------------------------------------------------
    # PATCH DISTANCE CALCULATION
    # --------------------------------------------------

    def calculate_patch_distances(
        self,
        query_features,
        normal_features,
        query_chunk_size=256
    ):

        query_features = query_features.float()
        normal_features = normal_features.float()

        distances = []

        for start in range(
            0,
            query_features.shape[0],
            query_chunk_size
        ):

            query_chunk = query_features[
                start:start + query_chunk_size
            ]

            chunk_distances = torch.cdist(
                query_chunk.unsqueeze(0),
                normal_features.unsqueeze(0),
                p=2
            )

            distances.append(
                chunk_distances.min(dim=2).values.squeeze(0)
            )

        return torch.cat(distances)

    # --------------------------------------------------
    # ANOMALY DETECTION
    # --------------------------------------------------

    def detect_anomaly(self, image_tensor, category):

        if category not in self.memory_banks:
            raise ValueError(
                f"Unsupported category: {category}"
            )

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(self.device)

        self.model.eval()

        with torch.inference_mode():

            features = self.model(image_tensor)

            layer2 = features["layer2"]
            layer3 = features["layer3"]

            layer3 = F.interpolate(
                layer3,
                size=layer2.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            combined = torch.cat(
                [layer2, layer3],
                dim=1
            )

            embeddings = combined.permute(
                0, 2, 3, 1
            ).reshape(-1, combined.shape[1])

            memory_bank = self.memory_banks[category]

            distances = self.calculate_patch_distances(
                embeddings,
                memory_bank
            )

            patch_map = distances.reshape(
                1,
                1,
                layer2.shape[-2],
                layer2.shape[-1]
            )

            heatmap = F.interpolate(
                patch_map,
                size=(256, 256),
                mode="bilinear",
                align_corners=False
            )

        return {
            "anomaly_score": float(distances.max().item()),
            "heatmap": heatmap.squeeze().cpu().numpy(),
            "patch_map": patch_map.squeeze().cpu().numpy()
        }


# --------------------------------------------------
# SERVICE INSTANCE
# --------------------------------------------------

patchcore_service = PatchCoreService()
