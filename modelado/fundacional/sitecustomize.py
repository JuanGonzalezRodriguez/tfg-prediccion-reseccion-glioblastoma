try:
    import torch
    torch.set_float32_matmul_precision("high")
except Exception as e:   # nunca debe tumbar el arranque
    import sys
    print(f"[sitecustomize] no se pudo fijar matmul_precision: {e}", file=sys.stderr)

import os as _os
if _os.environ.get("GTR_SEED"):
    try:
        import random as _random
        import numpy as _np
        import torch as _torch
        _s = int(_os.environ["GTR_SEED"])
        _random.seed(_s)
        _np.random.seed(_s)
        _torch.manual_seed(_s)
        _torch.cuda.manual_seed_all(_s)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
        import sys as _sys
        print(f"[sitecustomize] GTR_SEED={_s}: random/numpy/torch sembrados, "
              f"cudnn.deterministic=True (sin use_deterministic_algorithms)",
              file=_sys.stderr, flush=True)
    except Exception as e:   # nunca debe tumbar el arranque
        import sys
        print(f"[sitecustomize] no se pudo sembrar: {e}", file=sys.stderr)
