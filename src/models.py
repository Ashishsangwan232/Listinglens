"""Multimodal listing checker: CNN image encoder + transformer text encoder + fusion head.

            image ─► CNN ─────► proj ─┐
                       │              ├─► fusion ─► MLP ─► match logit
            title ─► Transformer ► proj ─┘
                       └─► attribute heads (articleType / baseColour / gender) ─► auto-fix
"""
import torch
import torch.nn as nn
from torchvision import models as tvm
from transformers import AutoConfig, AutoModel


def build_image_encoder(name: str, pretrained: bool):
    """Returns (backbone producing a pooled vector, feature dim, last conv block for Grad-CAM)."""
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        dim, cam = m.classifier[1].in_features, m.features[-1]
        m.classifier = nn.Identity()
    elif name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None)
        dim, cam = m.fc.in_features, m.layer4
        m.fc = nn.Identity()
    elif name == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        dim, cam = m.classifier[0].in_features, m.features[-1]
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"unknown image backbone {name}")
    return m, dim, cam


def mlp(i, o, p=0.2):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU(), nn.Dropout(p))


class ListingChecker(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.cfg = cfg
        self.img_enc, d_img, self.cam_layer = build_image_encoder(cfg.image_backbone, cfg.pretrained)
        self.txt_enc = (AutoModel.from_config(AutoConfig.from_pretrained(cfg.text_backbone))
                        if cfg.text_from_config else AutoModel.from_pretrained(cfg.text_backbone))
        d_txt = self.txt_enc.config.hidden_size
        if cfg.freeze_backbones:
            for p in list(self.img_enc.parameters()) + list(self.txt_enc.parameters()):
                p.requires_grad = False

        d = cfg.proj_dim
        self.img_proj, self.txt_proj = mlp(d_img, d), mlp(d_txt, d)
        fused = d * (2 if cfg.fusion == "concat" else 4)
        self.match_head = nn.Sequential(mlp(fused, d, 0.3), nn.Linear(d, 1))
        self.attr_heads = nn.ModuleDict({a: nn.Sequential(nn.Dropout(0.2), nn.Linear(d_img, len(vocab[a])))
                                         for a in cfg.attrs})

    # ---- encoders
    def encode_image(self, image):
        return self.img_enc(image)

    def encode_text(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        h = self.txt_enc(input_ids=input_ids, attention_mask=attention_mask,
                         inputs_embeds=inputs_embeds).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)                 # masked mean pooling
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)

    def fuse(self, f_img, f_txt):
        i, t = self.img_proj(f_img), self.txt_proj(f_txt)
        if self.cfg.fusion == "concat":
            return torch.cat([i, t], 1)
        return torch.cat([i, t, i * t, (i - t).abs()], 1)          # explicit agreement features

    def forward(self, image, input_ids=None, attention_mask=None, inputs_embeds=None):
        f_img = self.encode_image(image)
        f_txt = self.encode_text(input_ids, attention_mask, inputs_embeds)
        out = {"match": self.match_head(self.fuse(f_img, f_txt)).squeeze(1)}
        for a, head in self.attr_heads.items():
            out[a] = head(f_img)
        return out

    def param_groups(self):
        head = [p for n, p in self.named_parameters()
                if not n.startswith(("img_enc.", "txt_enc.")) and p.requires_grad]
        groups = [{"params": head, "lr": self.cfg.lr_head, "name": "head"}]
        if not self.cfg.freeze_backbones:
            groups += [{"params": list(self.img_enc.parameters()), "lr": self.cfg.lr_image, "name": "image"},
                       {"params": list(self.txt_enc.parameters()), "lr": self.cfg.lr_text, "name": "text"}]
        return groups
