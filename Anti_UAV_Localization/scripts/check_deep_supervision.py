"""
Deep supervision 변경 점검 (학습 시작 전 1회 실행, GPU 1분 이내).

확인 항목
  1. 기본 모델(deep_supervision=False)의 파라미터 수·state_dict 키가 기존과 같은가 (1,371,253)
  2. V2 체크포인트가 기본 모델에 strict로 그대로 로드되는가
  3. V2 → DS 모델 로드: allow 없으면 실패, allow 주면 성공 (보조 head 3개만 새로 초기화)
  4. eval 모드에서 DS 모델 출력 == 기본 모델 출력 (추론 동작 불변)
  5. 학습 모드 DS 출력 형태, DeepSupervisionLoss 동작
  6. DS 체크포인트를 기본 모델로 로드 가능 (보조 head 키 무시)

사용 (Anti_UAV_Localization 폴더):
    python scripts/check_deep_supervision.py --checkpoint checkpoints/frozen/v2_best_dut_v3.pth
"""
import argparse
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models import build_model  # noqa: E402
from utils.checkpoint import AUX_PREFIX, load_weights  # noqa: E402
from utils.losses import BCEDiceLoss, DeepSupervisionLoss  # noqa: E402

V2_PARAMS = 1_371_253


def check(cond: bool, msg: str):
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/frozen/v2_best_dut_v3.pth")
    args = p.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}, checkpoint={ckpt}")

    base_cfg = {"name": "ThinDyUNet", "in_channels": 3, "n_classes": 1, "base_ch": 64, "n_kernels": 3}
    base = build_model(base_cfg).to(dev)
    ds = build_model({**base_cfg, "deep_supervision": True}).to(dev)

    print("1. 구조")
    n_base = sum(p.numel() for p in base.parameters())
    n_ds = sum(p.numel() for p in ds.parameters())
    check(n_base == V2_PARAMS, f"기본 모델 파라미터 {n_base:,} == {V2_PARAMS:,}")
    check(not any(k.startswith(AUX_PREFIX) for k in base.state_dict()), "기본 모델에 aux_heads 키 없음")
    check(n_ds - n_base == 3 * (64 + 1), f"DS 추가 파라미터 {n_ds - n_base} (= 3 x 65, 추론 시 미사용)")

    print("2. V2 → 기본 모델 (strict)")
    load_weights(base, ckpt, dev)
    check(True, "로드 성공")

    print("3. V2 → DS 모델")
    try:
        load_weights(ds, ckpt, dev)
        check(False, "allow 없이 로드되면 안 됨")
    except RuntimeError:
        check(True, "allow 없으면 키 누락 오류 (기본 strict 유지)")
    load_weights(ds, ckpt, dev, allow_missing_prefixes=(AUX_PREFIX,))
    check(True, "allow_missing_prefixes=('aux_heads.',)로 로드 성공")

    print("4. eval 출력 동일성")
    torch.manual_seed(0)
    x = torch.randn(2, 3, 512, 512, device=dev)
    base.eval(); ds.eval()
    with torch.no_grad():
        yb, yd = base(x), ds(x)
    check(isinstance(yd, torch.Tensor), "DS 모델 eval 출력은 텐서 하나")
    diff = (yb - yd).abs().max().item()
    check(diff == 0.0, f"기본 vs DS eval 출력 최대 차이 = {diff}")

    print("5. 학습 모드 / 손실")
    ds.train()
    out = ds(x)
    check(isinstance(out, tuple) and len(out[1]) == 3, "학습 모드 출력 = (main, [aux x3])")
    check(all(a.shape == out[0].shape for a in out[1]), f"보조 출력 해상도 = {tuple(out[0].shape)}")
    tgt = (torch.rand_like(out[0]) > 0.99).float()
    base_loss = BCEDiceLoss()
    crit = DeepSupervisionLoss(base_loss, aux_weight=0.4)
    l_main = base_loss(out[0], tgt).item()
    l_all = crit(out, tgt).item()
    l_expect = l_main + 0.4 * sum(base_loss(a, tgt).item() for a in out[1])
    check(abs(l_all - l_expect) < 1e-4, f"DS 손실 {l_all:.5f} == main + 0.4·Σaux {l_expect:.5f}")
    check(abs(crit(out[0], tgt).item() - l_main) < 1e-6, "텐서 입력이면 base 손실과 동일 (val loss 정의 불변)")
    crit(out, tgt).backward()
    check(all(h.weight.grad is not None for h in ds.aux_heads), "보조 head로 gradient 흐름")

    print("6. DS 체크포인트 → 기본 모델")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ds.pth"
        torch.save({"model_state_dict": ds.state_dict()}, path)
        fresh = build_model(base_cfg).to(dev)
        load_weights(fresh, path, dev)
        check(True, "aux_heads 키를 버리고 로드 성공")

    print("\n모든 점검 통과")


if __name__ == "__main__":
    main()
