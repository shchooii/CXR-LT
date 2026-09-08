#!/usr/bin/env python3
"""Build the professor-facing all-loss baseline and HPO protocol report."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
LOSS_ORDER = ["bce", "hill", "focal", "cb", "db", "dr", "asl", "apl", "ral", "mfm", "pgl"]
MODEL_ORDER = ["basic", "comic-s"]
MODEL_LABEL = {"basic": "Basic", "comic-s": "COMIC-S"}
SHOT_GROUPS = {
    "head": [0, 2, 4, 12, 14, 16, 20, 24],
    "medium": [1, 3, 5, 6, 8, 9, 10, 13, 15, 22],
    "tail": [7, 11, 17, 18, 19, 21, 23, 25],
}
GROUP_BY_INDEX = {
    index: group for group, indices in SHOT_GROUPS.items() for index in indices
}
PLAN_PATH = ROOT / "tuning" / "all_loss_hpo_plan_v4.yaml"
DEFAULT_OUTPUT = ROOT / "reports" / "all_loss_hpo_professor_report.md"
BASELINE_PROTOCOL = "matrix-sweep-src4a6cb2df53"


def value_text(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def parameter_text(parameters: dict[str, Any]) -> str:
    return ", ".join(
        f"`{name.removeprefix('model.loss_kwargs.').removeprefix('model.')}`={value_text(value)}"
        for name, value in parameters.items()
    ) or "—"


def number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def delta_pp(value: float, baseline: float) -> str:
    return f"{100.0 * (value - baseline):+.3f}"


def table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    headers = list(headers)
    rendered = ["| " + " | ".join(headers) + " |"]
    rendered.append("| " + " | ".join(["---"] * len(headers)) + " |")
    rendered.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return rendered


def load_runs() -> dict[tuple[str, str], dict[str, Any]]:
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for model in MODEL_ORDER:
        for loss in LOSS_ORDER:
            pattern = (
                ROOT
                / "save"
                / "cxrlt-v2"
                / model
                / loss
                / f"protocol_{BASELINE_PROTOCOL}"
            )
            matches = sorted(pattern.glob("trial_*/seed_42/summary.json"))
            if len(matches) != 1:
                raise RuntimeError(f"expected one baseline for {model}/{loss}, found {len(matches)}")
            summary_path = matches[0]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            manifest_path = summary_path.with_name("manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if summary.get("status") != "completed" or manifest.get("status") != "completed":
                raise RuntimeError(f"incomplete baseline: {model}/{loss}")
            test_matches = sorted(
                (ROOT / "save" / "evaluations" / model / loss / "test").glob(
                    "checkpoint_*/test_metrics.json"
                )
            )
            if len(test_matches) != 1:
                raise RuntimeError(
                    f"expected one frozen test evaluation for {model}/{loss}, "
                    f"found {len(test_matches)}"
                )
            test_path = test_matches[0]
            test_result = json.loads(test_path.read_text(encoding="utf-8"))
            if test_result.get("status") != "completed":
                raise RuntimeError(f"incomplete test evaluation: {model}/{loss}")
            if Path(test_result["checkpoint"]).resolve() != Path(summary["best_checkpoint"]).resolve():
                raise RuntimeError(
                    f"test checkpoint does not match validation-selected best: {model}/{loss}"
                )
            runs[(model, loss)] = {
                "summary": summary,
                "manifest": manifest,
                "summary_path": summary_path,
                "validation_metrics": summary["metrics"],
                "metrics": test_result["metrics"],
                "test_path": test_path,
            }
    return runs


def add_overall_tables(lines: list[str], runs: dict[tuple[str, str], dict[str, Any]]) -> None:
    lines.extend(["## 3. 기본값 22개 결과", ""])
    lines.append(
        "모든 성능 값은 **seed 42 단일 실행의 frozen test 결과**다. 체크포인트 선택은 "
        "`val_map_macro`만 사용했고, 선택 후 test set을 평가했다. Δ는 같은 모델의 BCE 대비 "
        "test mAP 절대 percentage point(pp)이다. loss 크기 자체는 loss마다 척도가 달라 "
        "비교 순위로 사용하지 않는다."
    )
    lines.append("")
    for model in MODEL_ORDER:
        label = MODEL_LABEL[model]
        lines.extend([f"### 3.{1 if model == 'basic' else 2}. {label}: 판별·F1 핵심 지표", ""])
        bce = runs[(model, "bce")]["metrics"]["test_map_macro"]
        rows = []
        for loss in LOSS_ORDER:
            run = runs[(model, loss)]
            m = run["metrics"]
            rows.append([
                loss,
                int(run["summary"]["epoch"]) + 1,
                number(run["validation_metrics"]["val_map_macro"]),
                number(m["test_map_macro"]),
                delta_pp(m["test_map_macro"], bce),
                number(m["test_mauroc_macro"]),
                number(m["test_micro_ap"]),
                number(m["test_micro_auroc"]),
                number(m["test_f1_macro_0p5"]),
                number(m["test_f1_macro_valopt"]),
                number(m["test_f1_micro_0p5"]),
                number(m["test_f1_micro_valopt"]),
                number(m["test_balanced_accuracy_macro_0p5"]),
            ])
        lines.extend(table(
            ["Loss", "Best epoch", "Val mAP (selection)", "Test mAP ↑", "Δ BCE (pp)", "Test mAUROC ↑", "Test Micro AP ↑", "Test Micro AUROC ↑", "Test Macro F1@.5 ↑", "Test Macro F1@val-opt ↑", "Test Micro F1@.5 ↑", "Test Micro F1@val-opt ↑", "Test BalAcc@.5 ↑"],
            rows,
        ))
        lines.append("")

        lines.extend([f"### {label}: 랭킹·보정·멀티라벨 지표", ""])
        rows = []
        for loss in LOSS_ORDER:
            m = runs[(model, loss)]["metrics"]
            rows.append([
                loss,
                number(m["test_p_at_1"]), number(m["test_p_at_3"]), number(m["test_p_at_5"]),
                number(m["test_r_at_1"]), number(m["test_r_at_3"]), number(m["test_r_at_5"]),
                number(m["test_exact_match"]), number(m["test_hamming_loss"]), number(m["test_sample_f1"]),
                number(m["test_brier_micro"]), number(m["test_brier_balanced_macro"]),
                number(m["test_ece_macro"]), number(m["test_ece_micro"]),
            ])
        lines.extend(table(
            ["Loss", "P@1 ↑", "P@3 ↑", "P@5 ↑", "R@1 ↑", "R@3 ↑", "R@5 ↑", "Exact match ↑", "Hamming ↓", "Sample F1 ↑", "Brier micro ↓", "Balanced Brier ↓", "ECE macro ↓", "ECE micro ↓"],
            rows,
        ))
        lines.append("")


def add_group_tables(lines: list[str], runs: dict[tuple[str, str], dict[str, Any]]) -> None:
    lines.extend([
        "## 4. Head / Medium / Tail 분석",
        "",
        "그룹은 학습 빈도 기준으로 고정된 8/10/8개 클래스다. 각 그룹 표의 Δ AP도 같은 모델·같은 그룹의 BCE 대비 pp이다.",
        "",
    ])
    section = 1
    for model in MODEL_ORDER:
        for group in ("head", "medium", "tail"):
            label = MODEL_LABEL[model]
            lines.extend([f"### 4.{section}. {label} — {group.title()} ({len(SHOT_GROUPS[group])} classes)", ""])
            bce = runs[(model, "bce")]["metrics"][f"test_{group}_ap"]
            rows = []
            for loss in LOSS_ORDER:
                m = runs[(model, loss)]["metrics"]
                rows.append([
                    loss,
                    number(m[f"test_{group}_ap"]),
                    delta_pp(m[f"test_{group}_ap"], bce),
                    number(m[f"test_{group}_auroc"]),
                    number(m[f"test_{group}_micro_ap"]),
                    number(m[f"test_{group}_f1_macro_0p5"]),
                    number(m[f"test_{group}_f1_macro_valopt"]),
                    number(m[f"test_{group}_f1_micro_0p5"]),
                    number(m[f"test_{group}_balanced_accuracy"]),
                    number(m[f"test_{group}_ece"]),
                    number(m[f"test_{group}_brier"]),
                    number(m[f"test_{group}_brier_balanced"]),
                ])
            lines.extend(table(
                ["Loss", "AP ↑", "Δ BCE AP (pp)", "AUROC ↑", "Micro AP ↑", "Macro F1@.5 ↑", "Macro F1@opt ↑", "Micro F1@.5 ↑", "BalAcc ↑", "ECE ↓", "Brier ↓", "Bal. Brier ↓"],
                rows,
            ))
            lines.append("")
            section += 1


def add_per_class_appendix(lines: list[str], runs: dict[tuple[str, str], dict[str, Any]]) -> None:
    exemplar = runs[("basic", "bce")]["metrics"]
    classes = [
        key[len("test_class/") : -len("_ap")]
        for key in exemplar
        if key.startswith("test_class/") and key.endswith("_ap")
    ]
    if len(classes) != 26:
        raise RuntimeError(f"expected 26 per-class metric groups, found {len(classes)}")
    lines.extend([
        "## 부록 A. 26개 클래스별 전체 지표",
        "",
        "아래 22개 접이식 표는 원본 summary에 저장된 클래스별 AP, AUROC, F1, Brier 계열, ECE와 validation 최적 임계값을 모두 담는다.",
        "",
    ])
    for model in MODEL_ORDER:
        for loss in LOSS_ORDER:
            m = runs[(model, loss)]["metrics"]
            lines.extend([f"<details><summary>{MODEL_LABEL[model]} / {loss}</summary>", ""])
            rows = []
            for index, class_name in enumerate(classes):
                prefix = f"test_class/{class_name}_"
                rows.append([
                    class_name.replace("_", " "), GROUP_BY_INDEX[index],
                    number(m[prefix + "ap"]), number(m[prefix + "auroc"]),
                    number(m[prefix + "f1_0p5"]), number(m[prefix + "f1_valopt"]),
                    number(m[prefix + "brier"]), number(m[prefix + "brier_balanced"]),
                    number(m[prefix + "brier_positive"]), number(m[prefix + "brier_negative"]),
                    number(m[prefix + "ece"]), number(m[prefix + "threshold"], 2),
                ])
            lines.extend(table(
                ["Class", "Group", "AP ↑", "AUROC ↑", "F1@.5 ↑", "F1@opt ↑", "Brier ↓", "Bal. Brier ↓", "Pos. Brier ↓", "Neg. Brier ↓", "ECE ↓", "Threshold"],
                rows,
            ))
            lines.extend(["", "</details>", ""])


def add_raw_aggregate_appendix(lines: list[str], runs: dict[tuple[str, str], dict[str, Any]]) -> None:
    lines.extend([
        "## 부록 B. 원본 aggregate metric 전체",
        "",
        "본문의 가독성을 위해 핵심 지표를 선별했지만, 누락 없이 감사할 수 있도록 각 `test_metrics.json`의 클래스별 항목을 제외한 모든 numeric metric을 아래에 그대로 수록한다. `test_loss`는 loss 함수별 scale이 달라 loss 간 우열 비교에는 사용하지 않는다.",
        "",
    ])
    for model in MODEL_ORDER:
        for loss in LOSS_ORDER:
            metrics = runs[(model, loss)]["metrics"]
            rows = [
                [name, number(value, 8)]
                for name, value in metrics.items()
                if not name.startswith("test_class/")
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ]
            lines.extend([f"<details><summary>{MODEL_LABEL[model]} / {loss} — aggregate metrics</summary>", ""])
            lines.extend(table(["Metric", "Value"], rows))
            lines.extend(["", "</details>", ""])


def add_provenance(lines: list[str], runs: dict[tuple[str, str], dict[str, Any]]) -> None:
    lines.extend(["## 부록 C. 실행 provenance", ""])
    rows = []
    for model in MODEL_ORDER:
        for loss in LOSS_ORDER:
            run = runs[(model, loss)]
            summary = run["summary"]
            manifest = run["manifest"]
            rows.append([
                MODEL_LABEL[model], loss, manifest["trial_id"], int(summary["epoch"]) + 1,
                number(summary["best_score"], 6),
                number(run["metrics"]["test_map_macro"], 6),
                manifest["started_at"], manifest["finished_at"],
                str(run["test_path"].relative_to(ROOT)),
            ])
    lines.extend(table(
        ["Model", "Loss", "Trial ID", "Best epoch", "Val mAP (selection)", "Test mAP", "Started (UTC)", "Finished (UTC)", "Test metric source"],
        rows,
    ))
    lines.append("")


def add_hyperparameter_glossary(lines: list[str]) -> None:
    """Explain every parameter explicitly present in the compact HPO plan."""
    lines.extend([
        "### 2.3 하이퍼파라미터 용어집",
        "",
        "하이퍼파라미터는 학습으로 자동 추정되는 weight가 아니라, 학습 전에 사람이 정하는 optimizer·loss·탐색 제어 값이다. 아래에서 **탐색**은 후보마다 값을 바꾼다는 뜻이고 **고정**은 공정 비교를 위해 모든 후보에서 같게 둔다는 뜻이다.",
        "수식 전개와 실제 YAML key를 포함한 상세본은 [별도 수식·Grid 문서](hyperparameter_formulas_and_grid.md)에 정리했다.",
        "",
        "#### 2.3.1 공통 학습 하이퍼파라미터",
        "",
    ])
    lines.extend(table(
        ["파라미터", "이번 값/범위", "의미", "값이 커질 때", "이번 처리"],
        [
            ["`lr`", "1e-5 / 3e-5 / 1e-4", "AdamW가 한 번의 update에서 weight를 움직이는 크기", "학습은 공격적으로 빨라지지만 너무 크면 발산·과적합 위험이 커짐", "BCE만 탐색, 나머지 loss는 3e-5 고정"],
            ["`weight_decay`", "1e-5 / 1e-4 / 1e-3", "AdamW의 decoupled weight 감쇠; 큰 weight를 억제하는 정규화", "정규화가 강해져 과적합은 줄 수 있지만 지나치면 underfitting", "BCE만 탐색, 나머지는 1e-4 고정"],
            ["`batch_size`", "4", "GPU가 한 번에 forward/backward하는 영상 수", "VRAM 사용과 한 step의 표본 수가 증가", "고정"],
            ["`accumulate_grad_batches`", "2", "몇 micro-batch의 gradient를 모은 뒤 optimizer update할지", "update 빈도는 낮아지고 유효 batch가 커짐", "고정; 유효 batch=4×2=8"],
            ["`warmup_ratio`", "0.03", "전체 optimizer step 중 LR을 0에서 목표값까지 올리는 비율", "초기 학습이 더 보수적이지만 본 LR 구간이 줄어듦", "고정"],
            ["`total_steps`", "595,020", "cosine LR scheduler가 가정하는 전체 optimizer update 수", "LR 감소 곡선이 더 길고 완만해짐", "기본 20-epoch trajectory와 맞추기 위해 고정"],
        ],
    ))
    lines.extend(["", "#### 2.3.2 COMIC-S 전용 하이퍼파라미터", ""])
    lines.extend(table(
        ["파라미터", "이번 값", "의미", "값이 커질 때", "이번 처리"],
        [
            ["`lambda_m`", "1.0", "balanced classifier에 적용하는 주 loss(`modification_loss`)의 계수", "주 loss가 전체 objective에서 더 큰 비중을 차지", "고정"],
            ["`lambda_b`", "1.0", "head/tail branch와 balanced prediction을 맞추는 balance loss의 계수", "head-tail 균형 제약의 비중이 커짐", "고정"],
            ["`htb_gamma`", "2.0", "head와 tail 중 더 어려운 branch에 주는 difficulty weighting의 지수", "두 branch 난이도 차이에 더 민감하고 어려운 쪽에 weight가 집중됨", "고정"],
        ],
    ))
    lines.extend([
        "",
        "COMIC-S의 최종 학습 loss는 `lambda_m × modification_loss + lambda_b × balance_loss`다.",
        "",
        "#### 2.3.3 Loss별 하이퍼파라미터",
        "",
    ])
    lines.extend(table(
        ["Loss", "파라미터", "이번 값/범위", "무엇을 조절하는가", "값이 커질 때의 해석"],
        [
            ["bce", "loss 전용 없음", "—", "표준 binary cross entropy", "LR과 weight decay만 탐색"],
            ["hill", "`lamb` (λ)", "1 / 1.5 / 2", "negative target를 positive로 예측할 때 hill penalty의 크기", "false-positive 억제가 강해지는 경향"],
            ["hill", "`margin`", "1.0", "positive 확률 계산 전 positive logit에서 빼는 margin", "positive 판정을 더 어렵게 만들어 hard-positive 압력이 커짐"],
            ["hill", "`gamma`", "1 / 2 / 3", "positive 항의 focal 지수", "쉬운 positive의 기여를 더 줄이고 hard positive에 집중"],
            ["focal", "`gamma`", "1 / 2 / 3", "`(1-p_t)^gamma`로 쉬운 표본을 감쇠하는 지수", "쉬운 표본은 더 작게, 오분류·어려운 표본은 상대적으로 크게 반영"],
            ["cb", "`beta` (β)", "0.99 / 0.999 / 0.9999", "class effective number `(1-β^n)/(1-β)`를 통한 빈도 보정", "1에 가까울수록 실제 class count 차이를 더 반영해 rare-class 가중이 강해짐"],
            ["db", "`map_alpha`", "0.05 / 0.1 / 0.2", "rebalancing weight에 더하는 최소 바닥값", "모든 class weight의 공통 바닥이 올라가 상대적 reweighting 대비가 완만해짐"],
            ["db", "`map_beta`", "10", "frequency-based sigmoid mapping의 경사", "rare/common weight 전환이 더 급격해짐"],
            ["db", "`neg_scale`", "1 / 2 / 4", "negative logit regularization의 scale", "negative logit 분리가 강해지지만 negative weight 보정도 함께 변함"],
            ["db", "`focal_gamma`", "2", "DB 내부 focal modulation 지수", "쉬운 표본을 더 억제하고 어려운 표본에 집중"],
            ["dr", "`gamma1`", "2.5 / 5 / 7.5", "positive-negative ranking log-sum-exp의 score scale", "가장 큰 ranking 오류에 더 날카롭게 집중"],
            ["dr", "`gamma2`", "5 / 10 / 15", "negative robust term의 score scale", "점수가 큰 false-positive negative에 더 강하게 집중"],
            ["asl", "`gamma_neg`", "2 / 4 / 6", "negative label용 asymmetric focal 지수", "쉬운 negative를 더 강하게 무시해 양·음성 불균형을 완화"],
            ["asl", "`gamma_pos`", "0 / 1", "positive label용 focal 지수", "쉬운 positive도 더 감쇠하고 hard positive 비중을 높임"],
            ["asl", "`clip`", "0.05", "negative probability를 위로 이동·clip하여 매우 쉬운 negative loss를 차단", "더 많은 쉬운 negative를 사실상 무시; 이번에는 고정"],
            ["apl", "`gamma_neg`", "2 / 4 / 6", "negative label용 asymmetric focal 지수", "쉬운 negative 억제가 강해짐"],
            ["apl", "`gamma_pos`", "0", "positive label용 focal 지수", "이번에는 positive focal 감쇠를 사용하지 않도록 고정"],
            ["apl", "`epsilon_pos`", "0.5 / 1 / 2", "positive log-loss에 더하는 1차 polynomial correction 계수", "positive-side loss 곡선을 CE에서 더 크게 변형하며 hard-positive penalty 형상이 달라짐"],
            ["apl", "`epsilon_pos_pow`", "-2.5", "positive 2차 polynomial correction 계수", "음수 2차항으로 1차 보정을 상쇄·안정화; 고정"],
            ["apl", "`clip`", "0.05", "쉬운 negative loss 차단", "클수록 쉬운 negative를 더 무시; 고정"],
            ["ral", "`lamb` (λ)", "1 / 1.5 / 2", "negative 항에 적용하는 robust hill modulation의 크기", "false-positive negative에 대한 robust modulation이 강해지는 경향"],
            ["ral", "`gamma_neg`", "2 / 4 / 6", "negative asymmetric focal 지수", "쉬운 negative 억제가 강해짐"],
            ["ral", "`gamma_pos` / `clip` / `epsilon_pos` / `epsilon_pos_pow`", "0 / 0.05 / 1 / -2.5", "RAL의 APL 기반 positive·negative 안정화 설정", "이번 grid에서는 모두 고정"],
            ["mfm", "`gamma_neg`", "2 / 4 / 6", "class 희소도 weight에 추가되는 negative focal 기본 지수", "모든 class에서 쉬운 negative 억제가 강해지고 rare-class 보정과 결합"],
            ["mfm", "`gamma_pos`", "0 / 1", "positive focal 지수", "hard positive에 더 집중"],
            ["mfm", "`clip`", "0.05", "쉬운 negative loss 차단", "이번에는 고정"],
            ["pgl", "`positive_logit_scale`", "1 / 2 / 3", "positive target logit에 곱하는 scale", "positive logit separation이 더 강해짐"],
            ["pgl", "`negative_logit_scale`", "2 / 4 / 6", "confidence ratio와 함께 negative logit에 곱하는 기본 scale", "false-positive negative에 대한 logit regularization이 강해짐"],
            ["pgl", "`group_fraction`", "0.2 / 0.3 / 0.4", "빈도순 head와 tail edge group에 각각 배정하는 class 비율", "head/tail 그룹이 커지고 가운데 medium 그룹이 작아짐"],
            ["pgl", "`map_alpha` / `map_beta` / `focal_gamma` / `neg_scale`", "0.1 / 10 / 2 / 2", "PGL이 상속하는 DB rebalancing·focal 설정", "이번 grid에서는 고정"],
        ],
    ))
    lines.extend([
        "",
        "#### 2.3.4 탐색 알고리즘 제어값",
        "",
    ])
    lines.extend(table(
        ["제어값", "이번 값", "의미"],
        [
            ["`budgets`", "[2, 6] epochs", "모든 후보를 2 epoch 평가한 뒤 승격 후보만 최대 6 epoch까지 학습"],
            ["`reduction_factor`", "3", "첫 rung에서 대략 상위 1/3을 다음 rung으로 승격"],
            ["`patience`", "2", "승격 구간에서 validation mAP가 연속 2회 충분히 개선되지 않으면 중단"],
            ["`min_delta`", "0.0001", "개선으로 인정할 최소 validation mAP 증가량"],
            ["selection metric", "`val_map_macro`", "후보 선택에만 사용하며 test는 선택에 사용하지 않음"],
        ],
    ))
    lines.append("")


def build_report(start_kst: datetime) -> str:
    plan = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    runs = load_runs()
    generated_kst = datetime.now(timezone(timedelta(hours=9)))
    best_case = start_kst + timedelta(hours=157.5)
    max_budget = start_kst + timedelta(hours=180.0)
    conservative = start_kst + timedelta(hours=203.0)
    test_fast = timedelta(hours=4.0)
    test_slow = timedelta(hours=6.0)
    lines = [
        "# 전체 Loss 기본값 결과 및 Hyperparameter Tuning 계획",
        "",
        f"> 생성 시각: {generated_kst:%Y-%m-%d %H:%M KST}  ",
        f"> 기준 캠페인: `{plan['campaign']['name']}` / seed `{plan['campaign']['seed']}` / deadline `{plan['campaign']['deadline_kst']}`",
        "",
        "## 1. 결론 요약",
        "",
        "- **Test 기준으로는 Basic에서도 BCE가 1위가 아니다.** ASL 0.3359(+0.221 pp) > DB 0.3353(+0.160 pp) > PGL 0.3345(+0.086 pp) > BCE 0.3337 순이다.",
        "- **COMIC-S에서도 BCE가 1위가 아니다.** MFM 0.3371(+0.351 pp) > APL 0.3368(+0.322 pp) > RAL 0.3365(+0.290 pp) > BCE 0.3336 순이다.",
        "- 이 순위는 seed 42 한 번의 frozen test 결과라 통계적 우위를 뜻하지 않는다. HPO는 validation으로만 선택하고, 최종 선택 모델을 독립 seed와 test로 확인한다.",
        "- 기존 기본값 22개는 다시 학습하지 않고 검증된 incumbent로 재사용한다. 새 계산은 2 모델 × 11 loss의 compact grid 76개 변형 후보에만 쓴다.",
        "- Early stopping은 `patience=2`, `min_delta=1e-4`, non-finite 즉시 중단, rung 승격 시 patience 상태 reset으로 고정했다.",
        "",
        "## 2. Hyperparameter grid search 계획",
        "",
        "### 2.1 공통 탐색·선택 규칙",
        "",
        "- 총 22개 독립 study(Basic 11 + COMIC-S 11), 새 후보 총 76개(모델당 38개).",
        "- Successive Halving budget `2 → 6 epochs`, reduction factor `3`; 각 study 안에서 validation macro mAP 최대화.",
        "- **Test set은 HPO 선택에 사용하지 않는다.** 각 loss의 validation winner를 동결한 뒤 test를 한 번 평가하여 최종 논문 표를 만든다.",
        "- 기본값 실행은 동일 protocol의 외부 incumbent로 비교하되 새 tuner state로 복사하지 않는다. 기본값의 공정 비교 점수는 동일한 early-stop 관측 경로를 counterfactual replay해 계산한다.",
        "- 동일 seed 42, 동일 patient split, batch 4, gradient accumulation 2(유효 batch 8), 총 scheduler steps 595,020, warmup ratio 0.03을 고정한다.",
        "- Basic과 COMIC-S에 같은 loss grid를 적용하고, COMIC-S 구조 파라미터는 `lambda_m=1`, `lambda_b=1`, `htb_gamma=2`로 고정한다.",
        "",
        "### 2.2 Loss별 정확한 grid",
        "",
    ]
    rationales = {
        "bce": "공통 optimizer 민감도 확인. 기존 pilot 범위를 참고해 낮음/기본/높은 LR·WD의 모서리를 검사한다.",
        "hill": "양성 억제 강도 λ와 focal 강도 γ의 저·고 조합으로 핵심 상호작용을 포착한다.",
        "focal": "단일 핵심 축 γ를 1/2/3으로 비교하면 완만·기본·강한 focusing을 포함한다.",
        "cb": "유효 표본수 smoothing β를 0.99/0.999/0.9999로 로그 스케일에서 비교한다.",
        "db": "rebalancing map 강도와 negative scale의 저·고 2×2로 핵심 상호작용을 본다.",
        "dr": "결합된 두 shape 파라미터를 보수적/기본/공격적 묶음으로 검사한다.",
        "asl": "negative/positive focusing의 2×2 저·고 조합을 검사하고 clip은 표준값으로 고정한다.",
        "apl": "negative focusing과 positive polynomial 항의 2×2를 검사하며 나머지 안정화 항은 고정한다.",
        "ral": "rebalancing λ와 negative focusing의 2×2로 두 핵심 축의 상호작용을 검사한다.",
        "mfm": "negative/positive modulation의 2×2를 검사하고 clip은 동일하게 유지한다.",
        "pgl": "positive/negative logit scale 묶음과 group fraction의 2×2를 검사한다.",
    }
    grid_rows = []
    total = 0
    for loss in LOSS_ORDER:
        spec = plan["losses"][loss]
        variants = spec["variants"]
        total += len(variants) * len(MODEL_ORDER)
        grid_rows.append([
            loss,
            parameter_text(spec["default"]),
            "<br>".join(parameter_text(row) for row in variants),
            parameter_text(spec.get("fixed", {})),
            f"{len(variants)} × 2 models",
            rationales[loss],
        ])
    lines.extend(table(["Loss", "기존 기본값", "새 grid 후보", "추가 고정값", "새 실행 수", "이 범위가 충분한 이유"], grid_rows))
    lines.extend([
        "",
        f"새 후보 합계: **{total}개**. full Cartesian grid로 축을 계속 늘리면 계산량이 폭증하므로, 논문 마감 전에는 loss별 지배적인 1–2개 축과 상호작용을 우선 확인하는 compact grid가 합리적이다. 기본값이 중심점 역할을 하므로 탐색 공간의 중앙도 이미 관측되어 있다.",
        "",
    ])
    add_hyperparameter_glossary(lines)
    lines.extend([
        "### 2.4 Early stopping (`patience=2`) 의미",
        "",
        "- epoch마다 한 번 validation한다. e2 첫 rung은 2회 관측뿐이라 유한 metric 기준 patience 중단이 발생하지 않아 모든 후보가 공정하게 e2까지 간다.",
        "- 승격된 후보는 callback 상태를 reset한다. e6 구간의 첫 점은 새 best가 되고, 이후 **연속 2회** `min_delta=0.0001` 이상 개선하지 못하면 중단한다.",
        "- 따라서 승격 후보의 가장 빠른 유한 metric 중단은 전체 5 epoch 관측 후이며, NaN/Inf만 즉시 중단한다.",
        "- 빡빡하지만 1회 흔들림은 허용하므로 `patience=1`보다 일시적인 validation noise에 덜 취약하다.",
        "",
        "### 2.5 기존 BCE / COMIC-S tuning은 무엇이었고 어떻게 활용하는가",
        "",
        "- 이전 ML4H26 pilot의 Stage A1 Basic-BCE는 batch 20/GA 1 조건에서 LR `{3e-5, 6e-5, 1e-4}` × WD `{1e-5, 1e-4, 1e-3}` 9개를 3→6→12→20 epoch로 탐색했다. 선택 후보는 LR 3e-5/WD 1e-5였고 endpoint mAP은 e6 0.3121, e12 0.3006, e20 0.2814였다.",
        "- Stage A1 COMIC-S-BCE는 `lambda_m={0.5,1,2}` × `htb_gamma={1,2,3}` 9개(`lambda_b=1`)를 같은 방식으로 탐색했다. 선택 후보는 lambda_m 2/gamma 3였고 endpoint mAP은 e6 0.3111, e20 0.2820이었다.",
        "- Stage A2는 Basic warmup `{0,0.03,0.1}`와 COMIC-S optimizer 9개를 시작했으나 마감 압박 때문에 일부만 완료됐다. Basic warmup 0은 e3 0.3081/e6 0.3116이었고, COMIC-S optimizer는 완료된 e3 후보 중 LR 3e-5에서 WD 1e-5와 1e-4가 약 0.3082로 동률이었다.",
        "- 이 pilot은 batch/GA, scheduler total steps, endpoint-only 선택 및 source fingerprint가 현재 22개 기본값 protocol과 달라 **현재 grid의 직접 incumbent나 최종 결과로 합치지 않는다**. 대신 BCE 탐색 범위 설정과 예상 epoch 시간 산정의 사전 근거로 활용한다.",
        "- 중단한 `all-loss-grid-v3` (`patience=1`)의 부분 실행도 디스크에는 보존하지만 v4 선택·논문 표에서는 제외한다.",
        "",
    ])
    add_overall_tables(lines, runs)
    add_group_tables(lines, runs)
    lines.extend([
        "## 5. 실험 환경과 데이터 계약",
        "",
        "- 데이터: CXR-LT 26 labels, pseudolabel 미사용, 1024 px. train source 264,849 images/45,766 patients를 patient 단위 deterministic split하여 train 238,006 images/41,189 patients, validation 26,843 images/4,577 patients로 사용하며 patient overlap은 0이다.",
        "- HPO 동안 test 75,492 images/13,075 patients와 development 36,769 images/6,538 patients는 사용하지 않는다.",
        "- Backbone/head: pretrained ConvNeXt-Small + ML-Decoder. COMIC-S는 shared backbone과 head/tail/balanced 3개 classifier를 사용한다.",
        "- Optimizer/schedule: AdamW, 기본 LR 3e-5, WD 1e-4, cosine schedule, warmup 3%, BF16, deterministic mode, seed 42.",
        "- 증강: RandomResizedCrop(0.9–1.0), horizontal flip, shift/scale/rotate, brightness/contrast, distortion/noise/blur; validation은 resize+normalize만 적용한다.",
        "- Hardware: NVIDIA RTX 6000 Ada 48 GB 중 GPU 4–7 네 장 병렬; AMD EPYC 7513, RAM 약 503 GiB.",
        "- Software snapshot: Python 3.10.20, PyTorch 2.10.0+cu128, CUDA 12.8, cuDNN 9.10, Lightning 2.0.9, torchvision 0.25, timm 0.9.2, scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.0.2.",
        "- W&B는 비활성화하고 local manifest/summary/metrics JSON을 canonical record로 사용한다.",
        "",
        "## 6. 예상 시간",
        "",
        f"추정 기준 시작 시각은 **{start_kst:%Y-%m-%d %H:%M KST}**이다. 관측된 1 epoch 약 2.2–2.25시간과 4 GPU FIFO 배치를 사용했다.",
        "",
        "- 최대 예산: 16개 4-arm study × 16 GPU-epochs + 6개 2-arm study × 8 GPU-epochs = **304 GPU-epochs**.",
        "- `patience=2` 이론상 최소: 16×14 + 6×7 = **266 GPU-epochs**.",
        "- GPU별 예상 부하는 최소 약 63–70 epoch, 최대 약 72–80 epoch다.",
        f"- 빠른 경우 약 157.5시간 → **{best_case:%Y-%m-%d %H:%M KST}**.",
        f"- 모든 후보가 최대 budget을 쓰면 약 180시간 → **{max_budget:%Y-%m-%d %H:%M KST}**.",
        f"- 초기화·I/O·장애 여유를 포함한 보수적 상한 약 203시간 → **{conservative:%Y-%m-%d %H:%M KST}**.",
        "- 기존 frozen test 21개의 실측 평균은 checkpoint당 약 37분(최소 17분, 최대 66분)이었다. 22개 winner를 4 GPU에서 평가하면 이상적 합산은 약 3.2시간이며, 준비·집계 여유를 포함해 **4–6시간**을 배정한다.",
        f"- HPO + 22개 frozen test 전체 완료 예상: 빠른 경우 **{best_case + test_fast:%Y-%m-%d %H:%M}–{best_case + test_slow:%H:%M KST}**, 최대-budget 경우 **{max_budget + test_fast:%Y-%m-%d %H:%M}–{max_budget + test_slow:%H:%M KST}**, 보수적 경우 **{conservative + test_fast:%Y-%m-%d %H:%M}–{conservative + test_slow:%H:%M KST}**.",
        "- 최종 winner의 추가 다중 seed 재학습은 위 시간에 포함하지 않는다.",
        "",
        "## 7. 해석상 주의사항",
        "",
        "- validation mAP-best 체크포인트를 동결해 모든 test 보조 지표를 함께 읽었다. 따라서 test AUROC, F1, ECE 각각을 보고 체크포인트를 다시 고른 것이 아니다.",
        "- test의 `@val-opt` 지표는 validation에서 정한 클래스별 threshold를 test에 그대로 적용한 값이며, test threshold tuning은 하지 않았다.",
        "- 단일 seed의 0.1–0.3 pp 차이는 실행 변동일 수 있다. 특히 Basic의 ASL/DB/PGL/BCE와 COMIC-S의 MFM/APL/RAL/BCE는 다중 seed 확인이 필요하다.",
        "- Basic과 COMIC-S의 loss 값은 목적함수 구성과 scale이 달라 직접 비교하지 않는다.",
        "",
    ])
    add_per_class_appendix(lines, runs)
    add_raw_aggregate_appendix(lines, runs)
    add_provenance(lines, runs)
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--start-kst",
        help="estimated campaign start in YYYY-MM-DDTHH:MM+09:00 form",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_kst:
        start_kst = datetime.fromisoformat(args.start_kst)
        if start_kst.utcoffset() != timedelta(hours=9):
            raise ValueError("--start-kst must carry the +09:00 offset")
    else:
        start_kst = datetime.now(timezone(timedelta(hours=9)))
    report = build_report(start_kst)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
