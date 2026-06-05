from __future__ import annotations
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import timm
from vit.dataset import IMG_H, IMG_W, NUM_SPATIAL_PATCHES
DEFAULT_MODEL = 'vit_small_patch16_224'
DEFAULT_IMG_SIZE = (IMG_H, IMG_W)
DEFAULT_AUX_EMB = 32
DEFAULT_CLF_HIDDEN = 256

def patch_mask_to_attn_mask(patch_mask: torch.Tensor, *, include_cls: bool=True) -> torch.Tensor:
    if patch_mask.dtype != torch.bool:
        patch_mask = patch_mask.bool()
    if patch_mask.ndim != 2 or patch_mask.shape[1] != NUM_SPATIAL_PATCHES:
        raise ValueError(f'patch_mask must be (B, {NUM_SPATIAL_PATCHES}), got {tuple(patch_mask.shape)}')
    attend_spatial = ~patch_mask
    if include_cls:
        cls = torch.ones(patch_mask.shape[0], 1, dtype=torch.bool, device=patch_mask.device)
        token_attend = torch.cat([cls, attend_spatial], dim=1)
    else:
        token_attend = attend_spatial
    return token_attend[:, None, None, :]

def _init_linear_small(linear: nn.Linear, std: float=0.01) -> None:
    nn.init.normal_(linear.weight, std=std)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)

class AuxFeatureHead(nn.Module):

    def __init__(self, n_aux: int, aux_emb: int=DEFAULT_AUX_EMB) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_aux, aux_emb), nn.ReLU(inplace=True), nn.Linear(aux_emb, aux_emb), nn.ReLU(inplace=True))
        _init_linear_small(self.net[0])
        _init_linear_small(self.net[2])

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        return self.net(aux)

class MaskedScalogramViT(nn.Module):

    def __init__(self, model_name: str=DEFAULT_MODEL, num_classes: int=2, img_size: Tuple[int, int]=DEFAULT_IMG_SIZE, pretrained: bool=False, drop_rate: float=0.0, attn_drop_rate: float=0.0, drop_path_rate: float=0.0, head_drop_rate: float=0.0, *, use_aux: bool=False, n_aux: int=8, aux_emb: int=DEFAULT_AUX_EMB, clf_hidden: int=DEFAULT_CLF_HIDDEN, clf_dropout: float=0.3) -> None:
        super().__init__()
        self.img_size = tuple(img_size)
        self.num_classes = num_classes
        self.head_drop_rate = head_drop_rate
        self.drop_path_rate = drop_path_rate
        self.use_aux = use_aux
        self.n_aux = n_aux
        self.aux_emb = aux_emb
        vit_num_classes = 0 if use_aux else num_classes
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=vit_num_classes, img_size=img_size, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate)
        self.embed_dim = int(self.vit.num_features)
        self.aux_head: Optional[AuxFeatureHead] = None
        self.classifier: Optional[nn.Module] = None
        if use_aux:
            if n_aux < 1:
                raise ValueError('n_aux must be >= 1 when use_aux=True')
            self.aux_head = AuxFeatureHead(n_aux, aux_emb=aux_emb)
            drop_p = head_drop_rate if head_drop_rate > 0 else clf_dropout
            clf_in = self.embed_dim + aux_emb
            self.classifier = nn.Sequential(nn.Linear(clf_in, clf_hidden), nn.ReLU(inplace=True), nn.Dropout(p=drop_p), nn.Linear(clf_hidden, num_classes))
            _init_linear_small(self.classifier[0])
            _init_linear_small(self.classifier[3])
        elif head_drop_rate > 0:
            self._wrap_head_with_dropout(head_drop_rate)

    def _wrap_head_with_dropout(self, p: float) -> None:
        old_head = self.vit.head
        if not isinstance(old_head, nn.Linear):
            raise TypeError(f'expected Linear head, got {type(old_head)}')
        self.vit.head = nn.Sequential(nn.Dropout(p=p), nn.Linear(old_head.in_features, old_head.out_features, bias=old_head.bias is not None))
        self.vit.head[1].weight.data.copy_(old_head.weight.data)
        if old_head.bias is not None:
            self.vit.head[1].bias.data.copy_(old_head.bias.data)

    def _backbone_features(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        return self.vit(x, attn_mask=attn_mask)

    def forward(self, x: torch.Tensor, patch_mask: Optional[torch.Tensor]=None, aux: Optional[torch.Tensor]=None) -> torch.Tensor:
        attn_mask = None
        if patch_mask is not None:
            attn_mask = patch_mask_to_attn_mask(patch_mask)
        feat = self._backbone_features(x, attn_mask)
        if self.use_aux:
            if aux is None:
                raise ValueError('aux tensor required when use_aux=True')
            if self.aux_head is None or self.classifier is None:
                raise RuntimeError('aux_head/classifier not initialized')
            feat = torch.cat([feat, self.aux_head(aux)], dim=1)
            return self.classifier(feat)
        return feat

    def freeze_vit_backbone(self) -> None:
        for param in self.vit.parameters():
            param.requires_grad = False

    def unfreeze_vit_backbone(self) -> None:
        for param in self.vit.parameters():
            param.requires_grad = True

    def iter_head_parameters(self):
        if self.use_aux:
            if self.aux_head is not None:
                yield from self.aux_head.parameters()
            if self.classifier is not None:
                yield from self.classifier.parameters()
        else:
            yield from self.vit.head.parameters()

def create_masked_vit(model_name: str=DEFAULT_MODEL, num_classes: int=2, img_size: Union[int, Tuple[int, int]]=DEFAULT_IMG_SIZE, pretrained: bool=False, **kwargs) -> MaskedScalogramViT:
    if isinstance(img_size, int):
        img_size = (img_size, img_size)
    return MaskedScalogramViT(model_name=model_name, num_classes=num_classes, img_size=img_size, pretrained=pretrained, **kwargs)
