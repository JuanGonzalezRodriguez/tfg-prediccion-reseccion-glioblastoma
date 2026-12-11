"""una línea JSON por época con Val/AUROC, leída en vivo desde el host."""
import json
import os
import time

import torch
from lightning.pytorch.callbacks import Callback


class EpochJSONL(Callback):
    def __init__(self, path):
        self.path = path
        self.t0 = time.time()

    @staticmethod
    def _gb(valor):
        return round(valor / 1024**3, 3)

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        m = trainer.callback_metrics
        if "Val/AUROC" not in m:
            return
        fila = {
            "epoch": int(trainer.current_epoch),
            "val_auroc": float(m["Val/AUROC"]),
            "t_s": round(time.time() - self.t0, 1),
        }
        if torch.cuda.is_available():
            fila["vram_pico_reservada_gb"] = self._gb(torch.cuda.max_memory_reserved())
            fila["vram_pico_asignada_gb"] = self._gb(torch.cuda.max_memory_allocated())
        with open(self.path, "a") as f:
            f.write(json.dumps(fila) + "\n")
            f.flush()
            os.fsync(f.fileno())
