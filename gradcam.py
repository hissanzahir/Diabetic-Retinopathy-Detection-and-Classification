# gradcam.py
import torch
import numpy as np
import cv2
import base64
import io
from PIL import Image

class GradCAM:
    def __init__(self, model):
        self.model     = model
        self.model.eval()
        self._features = None
        self._grads    = None
        # Hook into last convolutional block of EfficientNet-B4
        # model.features[-1] is the final MBConv block (block index 8)
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self._save_features)
        target_layer.register_full_backward_hook(self._save_grads)

    def _save_features(self, module, input, output):
        self._features = output.detach()

    def _save_grads(self, module, grad_input, grad_output):
        self._grads = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, class_id: int,
                 orig_image_bytes: bytes) -> str:
        """Returns heatmap overlaid on original image as base64 PNG string."""
        self.model.zero_grad()
        output = self.model(tensor)
        output[0, class_id].backward()

        # Global average pool gradients over spatial dims → channel weights
        weights  = self._grads.mean(dim=[2, 3], keepdim=True)
        cam      = (weights * self._features).sum(dim=1, keepdim=True)
        cam      = torch.relu(cam).squeeze().cpu().numpy()
        cam      = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Overlay heatmap on original image resized to 380x380
        orig_img    = Image.open(io.BytesIO(orig_image_bytes)).convert("RGB")
        orig_np     = np.array(orig_img.resize((380, 380)))
        cam_resized = cv2.resize(cam, (380, 380))
        heatmap     = cv2.applyColorMap(
            (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = (orig_np * 0.6 + heatmap * 0.4).astype(np.uint8)

        pil_out = Image.fromarray(overlay)
        buf     = io.BytesIO()
        pil_out.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
