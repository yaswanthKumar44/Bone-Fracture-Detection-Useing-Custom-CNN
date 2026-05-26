import torch
import torch.nn as nn
import timm
import os

# Configuration
IMG_SIZE = 224

class EdgeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1)
        )

    def forward(self, x):
        x = self.model(x)
        return x.view(x.size(0), -1)

class HybridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b2",
            pretrained=True,
            num_classes=0
        )
        self.edge = EdgeCNN()
        fusion_dim = self.backbone.num_features + 64
        self.fc = nn.Linear(fusion_dim, 512)
        self.body_head = nn.Linear(512, 7)
        self.fracture_head = nn.Linear(512, 1)
        self.log_var_frac = nn.Parameter(torch.zeros(1))
        self.log_var_body = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feat1 = self.backbone(x)
        feat2 = self.edge(x)
        fused = torch.cat([feat1, feat2], dim=1)
        fused = self.fc(fused)
        body_logits = self.body_head(fused)
        frac_logits = self.fracture_head(fused).squeeze()
        return frac_logits, body_logits

def export_to_onnx(model_path, onnx_path):
    device = torch.device("cpu")
    model = HybridNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    
    # Export the model
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['fracture_logits', 'body_logits'],
        dynamic_axes={'input': {0: 'batch_size'}, 'fracture_logits': {0: 'batch_size'}, 'body_logits': {0: 'batch_size'}}
    )
    print(f"Model exported to {onnx_path}")

if __name__ == "__main__":
    MODEL_PATH = "best_model.pth"
    ONNX_PATH = "model.onnx"
    if os.path.exists(MODEL_PATH):
        export_to_onnx(MODEL_PATH, ONNX_PATH)
    else:
        print(f"Error: {MODEL_PATH} not found.")
