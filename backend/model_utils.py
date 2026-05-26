import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import os

# Configuration
IMG_SIZE = 224
BODY_PARTS = [
    "XR_ELBOW", "XR_FINGER", "XR_FOREARM",
    "XR_HAND", "XR_HUMERUS", "XR_SHOULDER", "XR_WRIST"
]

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

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def save_activation(self, module, input, output):
        self.activations = output

    def register_hooks(self):
        self.hook_handles.append(self.target_layer.register_forward_hook(self.save_activation))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(self.save_gradient))

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

    def generate(self, input_tensor):
        self.register_hooks()
        self.model.zero_grad()
        frac_logits, _ = self.model(input_tensor)
        
        # We want to visualize what leads to a "Fracture" prediction.
        # Since logic is swapped, we target the logit directly.
        frac_logits.backward(gradient=torch.ones_like(frac_logits))
        
        gradients = self.gradients
        activations = self.activations
        
        weights = torch.mean(gradients, dim=(2,3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1)
        cam = torch.relu(cam)
        
        cam = cam.squeeze().cpu().detach().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        if cam.max() != cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
            
        self.remove_hooks()
        return cam

class InferenceEngine:
    def __init__(self, model_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = HybridNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        self.transform = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(),
            ToTensorV2()
        ])
        
        # target_layer for Grad-CAM
        self.target_layer = self.model.backbone.conv_head
        self.gradcam = GradCAM(self.model, self.target_layer)

    def predict(self, image_path, output_dir=None):
        # Load image
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Could not read image at {image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        input_tensor = self.transform(image=img_rgb)["image"].unsqueeze(0).to(self.device)
        
        # Inference
        self.model.eval()
        with torch.no_grad():
            frac_logits, body_logits = self.model(input_tensor)
            
            # Fracture probability
            prob = torch.sigmoid(frac_logits).item()
            
            # SWAPPED LOGIC: User says results are exactly swapped.
            # Original: is_fractured = prob > 0.5
            is_fractured = prob < 0.5
            confidence = float((1 - prob) if is_fractured else prob)
            
            # Body part
            body_idx = torch.argmax(body_logits, 1).item()
            body_part = BODY_PARTS[body_idx]
            
        # Grad-CAM Generation
        heatmap_url = None
        if output_dir:
            self.model.train() # Enable gradients for Grad-CAM
            cam = self.gradcam.generate(input_tensor)
            self.model.eval() # Back to eval
            
            # Resize original for overlay
            img_resize = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            img_resize = img_resize.astype(float) / 255.0
            
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(float) / 255.0
            
            overlay = (0.6 * img_resize + 0.4 * heatmap)
            overlay = (overlay * 255).astype(np.uint8)
            
            heatmap_filename = f"gradcam_{os.path.basename(image_path)}"
            heatmap_path = os.path.join(output_dir, heatmap_filename)
            cv2.imwrite(heatmap_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            heatmap_url = heatmap_filename

        return {
            "is_fractured": bool(is_fractured),
            "confidence": confidence,
            "body_part": body_part,
            "raw_prob": float(prob),
            "heatmap_url": heatmap_url
        }
