"""
DS 실험 평가 파이프라인 (2026-11-29) — 미리 정한 규칙대로 한 번에 실행한다.

단계
  A. 트래커 설정 선택: V2 확률맵으로 튜닝용 시퀀스에서 후보 9개(기존 #1~#8) 평가
     → 선택 기준: 픽셀 UAV IoU(track 행) 최대 (동률이면 후보 순서상 앞의 것)
  B. 보고: V2 / 대조군 / DS 세 모델 × {보고용 시퀀스, 전체 20} × 선택된 설정
     (all 행 = 트래커 없는 세그멘테이션 원본, track 행 = 트래커 결합)
  C. 참고: V2로 보고용 시퀀스에서 후보 9개 전부 (구성요소 누적 ablation 표용, 선택에는 쓰지 않음)

모델 선택(DS·대조군의 best epoch)은 학습 스크립트가 val_dut val_loss로 이미 정했다.
트래커 설정은 V2 기준으로 한 번만 고르고 세 모델에 똑같이 적용한다.

시퀀스 구성은 git에 올리지 않는 configs/local/ds_eval_seqsets.json에서 읽는다.
  형식: {"tune": {"key": 실행이름용, "label": 표시용, "sequences": [...]}, "report": {...}}

이미 끝난 실행(summary.json 있음)은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 한다.
결과: results/tracking/ds20261129_summary.md / .csv

사용 (Anti_UAV_Localization 폴더, tmux 안에서):
    PYTHONUNBUFFERED=1 python scripts/ds_eval_pipeline.py 2>&1 | tee logs/ds_eval_20261129.log
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "tracking"
PREFIX = "ds20261129"
CFG = "configs/train_config_dut_ctrl.yaml"  # deep_supervision=false → DS 체크포인트는 보조 head를 버리고 로드

MODELS = {
    "v2": "checkpoints/frozen/v2_best_dut_v3.pth",
    "ctrl": "checkpoints/a5000_20261128_ctrl/best_model.pth",
    "ds": "checkpoints/a5000_20261128_ds/best_model.pth",
}
SEQSET_FILE = ROOT / "configs" / "local" / "ds_eval_seqsets.json"
if not SEQSET_FILE.exists():
    sys.exit(f"시퀀스 구성 파일 없음: {SEQSET_FILE}")
_SETS = json.loads(SEQSET_FILE.read_text(encoding="utf-8"))
TUNE, REPORT = _SETS["tune"]["key"], _SETS["report"]["key"]
TUNE_LABEL, REPORT_LABEL = _SETS["tune"]["label"], _SETS["report"]["label"]
SEQSETS = {TUNE: _SETS["tune"]["sequences"], REPORT: _SETS["report"]["sequences"], "all20": None}

G4 = ["--gate-dims", "4", "--gate-chi2", "13.28"]
MEAN = ["--score-mode", "mean", "--init-thresh", "0.9"]
CANDIDATES = {  # tracking_구현_진행.md 표의 #1~#8과 같은 순서·옵션
    "c1_perframe_sel":   ["--mode", "per_frame"],
    "c1e_perframe_exp":  ["--mode", "per_frame", "--mask-mode", "expand"],
    "c2_kf_sel_box":     ["--mode", "kalman"],
    "c3_kf_exp_box":     ["--mode", "kalman", "--mask-mode", "expand"],
    "c4_kf_sel_mask":    ["--mode", "kalman", "--coast-output", "mask"],
    "c5_kf_exp_mask":    ["--mode", "kalman", "--mask-mode", "expand", "--coast-output", "mask"],
    "c6_c5_gate4":       ["--mode", "kalman", "--mask-mode", "expand", "--coast-output", "mask"] + G4,
    "c7_c5_mean":        ["--mode", "kalman", "--mask-mode", "expand", "--coast-output", "mask"] + MEAN,
    "c8_c7_gate4":       ["--mode", "kalman", "--mask-mode", "expand", "--coast-output", "mask"] + MEAN + G4,
}


def run(model: str, seqset: str, cand: str) -> dict:
    name = f"{PREFIX}_{model}_{seqset}_{cand}"
    summ = OUT / name / "summary.json"
    if not summ.exists():
        cmd = [sys.executable, "src/track_eval.py", "--config", CFG, "--checkpoint", MODELS[model],
               "--run-name", name] + CANDIDATES[cand]
        if SEQSETS[seqset]:
            cmd += ["--include-sequences"] + SEQSETS[seqset]
        print(f"\n>>> {name}\n    {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    else:
        print(f"[skip] {name} (이미 있음)", flush=True)
    agg = json.loads(summ.read_text(encoding="utf-8"))["aggregate"]
    px = agg["pixel"]
    row = {"model": model, "seqset": seqset, "candidate": cand, "run": name,
           "n_images": px["all"]["n_images"],
           "postprocess_ms": agg.get("postprocess_ms_per_frame"),
           "sot_success_auc": agg["sequence_mean"].get("success_auc")}
    for k in ("all", "track"):
        for m in ("recall", "precision", "uav_iou", "dice", "uav_iou_per_image",
                  "absent_frames_with_pred", "absent_frames"):
            row[f"{k}_{m}"] = px[k][m]
    return row


def fmt(r: dict, k: str) -> str:
    return (f"{r[f'{k}_recall']:.4f} | {r[f'{k}_precision']:.4f} | {r[f'{k}_uav_iou']:.4f} | "
            f"{r[f'{k}_dice']:.4f} | {r[f'{k}_absent_frames_with_pred']:,}/{r[f'{k}_absent_frames']:,}")


def main():
    for m, p in MODELS.items():
        if not (ROOT / p).exists():
            sys.exit(f"체크포인트 없음: {m} = {p}")
    rows = []

    print("=" * 70 + f"\nA. 트래커 설정 선택 (V2, {TUNE_LABEL})\n" + "=" * 70, flush=True)
    tune = [run("v2", TUNE, c) for c in CANDIDATES]
    rows += tune
    best = max(tune, key=lambda r: r["track_uav_iou"])  # max는 동률 시 앞의 것을 고른다
    chosen = best["candidate"]
    print(f"\n선택된 설정: {chosen} ({TUNE_LABEL} track UAV IoU {best['track_uav_iou']:.4f})", flush=True)

    print("=" * 70 + f"\nB. 보고: 세 모델 × {{{REPORT}, all20}}\n" + "=" * 70, flush=True)
    report = [run(m, s, chosen) for s in (REPORT, "all20") for m in MODELS]
    rows += report

    print("=" * 70 + f"\nC. 참고: V2 × {REPORT} × 후보 전체\n" + "=" * 70, flush=True)
    abl = [run("v2", REPORT, c) for c in CANDIDATES]
    rows += abl

    # 저장
    uniq = {r["run"]: r for r in rows}
    with open(OUT / f"{PREFIX}_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(uniq.values())).keys()))
        w.writeheader()
        w.writerows(uniq.values())

    H = "| R | P | UAV IoU | Dice | 부재 프레임 오탐 |"
    lines = [f"# DS 실험 평가 ({PREFIX})", "",
             "[본 연구 실측, DL PC A5000, FP32, threshold 0.5, 픽셀 micro]. "
             f"트래커 설정은 V2·{TUNE_LABEL}에서 선택, 보고는 {REPORT_LABEL} 기준", "",
             f"## A. 트래커 설정 선택 (V2, {TUNE_LABEL}) → **{chosen}**", "",
             "| 후보 " + H, "|---" * 6 + "|"]
    lines += [f"| {r['candidate']} | {fmt(r, 'track')} |" for r in tune]
    lines += ["", f"## B. 보고 (트래커 = {chosen})", ""]
    for s in (REPORT, "all20"):
        lines += [f"### {s}", "", "| 모델 | 구분 " + H, "|---" * 7 + "|"]
        for r in report:
            if r["seqset"] == s:
                lines.append(f"| {r['model']} | 세그멘테이션만 | {fmt(r, 'all')} |")
                lines.append(f"| {r['model']} | + 트래커 | {fmt(r, 'track')} |")
        lines.append("")
    lines += [f"## C. 참고: V2 × {REPORT_LABEL} × 후보 전체 (선택에 사용 안 함)", "", "| 후보 " + H, "|---" * 6 + "|"]
    lines += [f"| 원본 (트래커 없음) | {fmt(abl[0], 'all')} |"]
    lines += [f"| {r['candidate']} | {fmt(r, 'track')} |" for r in abl]
    (OUT / f"{PREFIX}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {OUT / (PREFIX + '_summary.md')}")


if __name__ == "__main__":
    main()
