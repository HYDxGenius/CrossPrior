#!/bin/bash
# Fetch the three frozen/initial weights into <repo>/weights and verify them.
#  last_openai_b_16.pt             student init: LAST-ViT release of CLIP ViT-B/16 (github.com/ChengShiest/LAST-ViT)
#  dinov2_base.pth                 DINOv2 ViT-B/14 (facebookresearch/dinov2), used only by the CrossPrior teacher
#  openai_clip_vit_b16_openclip.pt frozen CLIP ViT-B/16 (OpenAI weights through open_clip), the zero-shot witness
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); W=${FGSSL_WEIGHTS:-$REPO/weights}; mkdir -p "$W"; cd "$W"
PY=${PY:-python}
get() { [ -f "$2" ] || curl -fL --retry 5 -o "$2" "$1"; }
get https://github.com/ChengShiest/LAST-ViT/releases/download/weights/openai_b_16.pt last_openai_b_16.pt
get https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth dinov2_base.pth
if [ ! -f openai_clip_vit_b16_openclip.pt ]; then
  $PY - <<'PY'
import torch, open_clip
m = open_clip.create_model('ViT-B-16', pretrained='openai', force_quick_gelu=True)
torch.save(m.state_dict(), 'openai_clip_vit_b16_openclip.pt'); print('saved open_clip ViT-B-16 (openai)')
PY
fi
if [ "${1:-}" = "--extra" ]; then   # only for the prior-family ablation (journal version)
  get https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth dinov2_small.pth
  get https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth dinov2_large.pth
  get https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth mae_pretrain_vit_base.pth
fi
# sha256 of the files used for the reference runs (the open_clip export is re-serialised, so only a strict load is checked)
sha256sum -c - <<'EOF'
78c5d02526b36c1e74893db70d16350bd3502d380f67632925d4bd1aa8f74554  last_openai_b_16.pt
0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73  dinov2_base.pth
EOF
cd "$REPO/code" && FGSSL_WEIGHTS="$W" $PY - <<'PY'
import os, torch, open_clip
W = os.environ['FGSSL_WEIGHTS']
sd = torch.load(os.path.join(W, 'openai_clip_vit_b16_openclip.pt'), map_location='cpu', weights_only=False)
open_clip.create_model('ViT-B-16', pretrained=None, force_quick_gelu=True).load_state_dict(sd, strict=True)
from semilearn.nets.dinov2_ext.dinov2 import DINOv2
DINOv2('base').load_state_dict(torch.load(os.path.join(W, 'dinov2_base.pth'), map_location='cpu'), strict=True)
print('weights OK (open_clip strict load, DINOv2 strict load)')
PY
