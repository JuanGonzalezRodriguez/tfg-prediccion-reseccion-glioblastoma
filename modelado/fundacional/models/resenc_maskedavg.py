"""ResEncoder con POOLING ESPACIAL en vez del GAP."""

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel as DDP
from torch._dynamo import OptimizedModule
import torch.distributed as dist

from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

from base_model import BaseModel
from models.classification_head import ClassificationHead

POOLING_ACTIVO = "masked_avg"
print(f"[resenc_maskedavg] MODULO PROPIO CARGADO — pooling={POOLING_ACTIVO} "
      f"(si no ves esta linea, se esta usando el resenc.py de la imagen: GAP)",
      flush=True)


def masked_avg_pool(fmap, mask, eps_bin=0.5):
    """(B,C,d,h,w) x (B,1,D,H,W) -> (B,C). Promedio del mapa SOLO dentro del tumor."""
    m = (mask > eps_bin).to(fmap.dtype)
    m = (F.adaptive_max_pool3d(m, fmap.shape[2:]) > 0).to(fmap.dtype)   # (B,1,d,h,w)
    n = m.sum(dim=(2, 3, 4))   # (B,1)
    vacia = n.squeeze(1) == 0
    out = (fmap * m).sum(dim=(2, 3, 4)) / n.clamp(min=1.0)
    if vacia.any():
        out = torch.where(vacia.unsqueeze(1), fmap.mean(dim=(2, 3, 4)), out)
    return out, int(vacia.sum().item())


class ResEncoder(Module):
    def __init__(self, **hypparams):
        super(ResEncoder, self).__init__()
        self.in_ch = int(hypparams["input_channels"])
        self.pool_mode = hypparams.get("pool_mode", "masked_avg")
        self.masked_avg_fallbacks = 0
        self._assert_hecho = False

        self.res_unet = ResidualEncoderUNet(
            self.in_ch,
            n_stages=6,
            features_per_stage=[32, 64, 128, 256, 320, 320],
            conv_op=torch.nn.modules.conv.Conv3d,
            kernel_sizes=[[3, 3, 3]] * 6,
            strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
            n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
            n_conv_per_stage_decoder=[1, 1, 1, 1, 1],
            conv_bias=True,
            norm_op=torch.nn.modules.instancenorm.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-05, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            num_classes=hypparams["num_classes"],
        )
        self.res_unet.encoder.return_skips = False

        if hypparams["pretrained"]:
            self.res_unet = load_pretrained_weights(self.res_unet, hypparams["chpt_path"])
            metodo = hypparams["finetune_method"]
            if metodo == "full":
                pass
            elif metodo == "linear_probing":
                for _, p in self.res_unet.named_parameters():
                    p.requires_grad = False
            elif metodo.startswith("partial:"):
                n_last = int(metodo.split(":")[1])
                for _, p in self.res_unet.named_parameters():
                    p.requires_grad = False
                stages = self.res_unet.encoder.stages
                for st in list(stages)[-n_last:]:
                    for p in st.parameters():
                        p.requires_grad = True
                tot = sum(p.numel() for p in self.res_unet.encoder.parameters())
                ent = sum(p.numel() for p in self.res_unet.encoder.parameters() if p.requires_grad)
                print(f"[resenc_maskedavg] descongelado PARCIAL: ultimos {n_last} de "
                      f"{len(stages)} stages — {ent/1e6:.1f}M/{tot/1e6:.1f}M params "
                      f"entrenables del encoder ({100*ent/tot:.1f} %)", flush=True)
            else:
                raise ValueError(f"finetune_method no reconocido: {metodo!r}")

    def forward(self, x):
        # separar imagen y máscara ANTES del encoder (ver docstring)
        if x.shape[1] == self.in_ch + 1:
            img, mask = x[:, :self.in_ch], x[:, self.in_ch:]
        elif x.shape[1] == self.in_ch and self.pool_mode != "masked_avg":
            img, mask = x, None
        else:
            raise RuntimeError(
                f"pool_mode={self.pool_mode!r} necesita la mascara como ultimo canal: "
                f"se esperaban {self.in_ch + 1} canales (imagen + mascara) y llegaron "
                f"{x.shape[1]}. Revisa que el dataset sea el que concatena la mascara "
                f"(datasets/gtr_t1ce.py o gtr_multimodal.py de este repo, montados).")

        fmap = self.res_unet.encoder(img)   # (B, 320, 5, 5, 5) PRE-GAP

        if self.pool_mode == "masked_avg":
            out, nfb = masked_avg_pool(fmap, mask)
            self.masked_avg_fallbacks += nfb
        elif self.pool_mode == "avg":
            out = fmap.mean(dim=[2, 3, 4])   # el GAP: SOLO para reproducir
        else:
            raise ValueError(f"pool_mode no soportado: {self.pool_mode!r}")

        self._assert_no_es_gap(fmap, out)
        return out

    def _assert_no_es_gap(self, fmap, out):
        """ASSERT ANTI-GAP. Un pooling equivocado no lanza ningún error: entrena,"""
        if self._assert_hecho or self.pool_mode != "masked_avg":
            return
        with torch.no_grad():
            gap = fmap.mean(dim=[2, 3, 4])
            if torch.allclose(out.float(), gap.float(), rtol=1e-4, atol=1e-6):
                raise RuntimeError(
                    "ASSERT ANTI-GAP: el vector que llega al clasificador es IDENTICO "
                    "al global average pooling. O el mount de models/resenc.py no gano "
                    "al fichero de la imagen Docker, o la mascara marca TODAS las "
                    "celdas del mapa. Las dos posibilidades invalidan el experimento. "
                    "Se aborta a proposito.")
            d = (out.float() - gap.float()).abs().max().item()
            print(f"[resenc_maskedavg] ASSERT ANTI-GAP OK — masked_avg difiere del GAP "
                  f"(max|dif| = {d:.4f}); pooling activo = {self.pool_mode}", flush=True)
        self._assert_hecho = True


class ResEncoder_Classifier(BaseModel):
    def __init__(self, **hypparams):
        super(ResEncoder_Classifier, self).__init__(**hypparams)
        self.encoder = ResEncoder(**hypparams)
        self.cls_head = ClassificationHead(
            320,
            hypparams["num_classes"],
            dropout=hypparams["classification_head_dropout"],
            patch_aggregation_method=hypparams["token_aggregation_method"],
        )

    def forward(self, x):
        return self.cls_head(self.encoder(x))


def load_pretrained_weights(resenc_model, pretrained_weights_file):
    """Idéntica a la del framework (models/resenc.py). Se copia porque este módulo"""
    if dist.is_initialized():
        saved_model = torch.load(pretrained_weights_file,
                                 map_location=torch.device("cuda", dist.get_rank()),
                                 weights_only=True)
    else:
        saved_model = torch.load(pretrained_weights_file, weights_only=True)
    pretrained_dict = saved_model["network_weights"]

    mod = resenc_model.module if isinstance(resenc_model, DDP) else resenc_model
    if isinstance(mod, OptimizedModule):
        mod = mod._orig_mod
    model_dict = mod.state_dict()

    k_in = "encoder.stem.convs.0.all_modules.0.weight"
    in_model = model_dict[k_in].shape[1]
    in_pre = pretrained_dict[k_in].shape[1]

    if in_model != in_pre:
        assert in_pre == 1, (f"canales incompatibles: preentrenado {in_pre}, red {in_model}")
        rep = pretrained_dict[k_in].repeat(1, in_model, 1, 1, 1) / in_model
        ptr = pretrained_dict[k_in].data_ptr()
        for key, w in pretrained_dict.items():
            if w.data_ptr() == ptr:
                pretrained_dict[key] = rep
        if "VariableSparkMAETrainer" in pretrained_weights_file:
            pretrained_dict["encoder.stem.convs.0.conv.weight"] = rep
            pretrained_dict["decoder.encoder.stem.convs.0.conv.weight"] = rep
        print(f"[resenc_maskedavg] stem preentrenado mono-canal replicado a "
              f"{in_model} canales (early fusion).", flush=True)

    skip = [".seg_layers.", "decoder.stages", "decoder.transpconvs"]
    final = {}
    for key, v in pretrained_dict.items():
        if key in model_dict and all(i not in key for i in skip):
            assert model_dict[key].shape == v.shape, f"shape distinta en {key}"
            final[key] = v
    model_dict.update(final)
    mod.load_state_dict(model_dict)
    return mod
