"""체크포인트 저장/로드."""

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_loss: float,
    scheduler=None,
    scaler=None,
    val_metrics: Optional[dict] = None,
) -> None:
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "val_metrics": val_metrics,
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    torch.save(state, path)


AUX_PREFIX = "aux_heads."  # deep supervision 보조 head (추론에 쓰지 않음)


def load_weights(
    model: nn.Module,
    ckpt_path: Path,
    device: torch.device,
    allow_missing_prefixes: Tuple[str, ...] = (),
) -> dict:
    """가중치만 로드한다 (파인튜닝/평가용). 원본 체크포인트 dict를 돌려준다.

    학습 스크립트가 저장한 전체 dict와 state_dict만 담긴 파일을 모두 받는다.

    - 기본 동작은 strict 로드와 같다 (키가 하나라도 어긋나면 오류).
    - 체크포인트에만 있는 `aux_heads.*` 키(deep supervision 보조 head)는 버린다
      → DS로 학습한 체크포인트를 DS 없는 config로 평가할 수 있다.
      이 키는 DS 체크포인트에만 있으므로 기존 체크포인트의 동작은 바뀌지 않는다.
    - allow_missing_prefixes: 모델에만 있어도 되는 키 접두사
      (예: V2 가중치로 DS 모델을 파인튜닝할 때 ("aux_heads.",)).
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    model_keys = set(model.state_dict().keys())
    state_dict = {k: v for k, v in state_dict.items()
                  if not (k.startswith(AUX_PREFIX) and k not in model_keys)}

    result = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith(tuple(allow_missing_prefixes))]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(
            f"체크포인트 키 불일치 ({ckpt_path})\n"
            f"  missing: {bad_missing}\n  unexpected: {result.unexpected_keys}"
        )
    if result.missing_keys:
        print(f"  [load_weights] 새로 초기화된 키 {len(result.missing_keys)}개: {result.missing_keys}")
    return ckpt


def resume_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ckpt_path: Path,
    device: torch.device,
    scheduler=None,
    scaler=None,
) -> Tuple[int, float]:
    """가중치 + optimizer/scheduler 상태까지 복원. (다음 epoch, best_val_loss) 반환."""
    ckpt = load_weights(model, ckpt_path, device)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt["epoch"] + 1, ckpt.get("best_val_loss", float("inf"))
