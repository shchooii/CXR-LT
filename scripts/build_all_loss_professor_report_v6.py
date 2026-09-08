#!/usr/bin/env python3
"""Build the result-free planning report for the all-loss v6 campaign.

The builder intentionally reads only ``all_loss_hpo_plan_v6.yaml``. It never
discovers training state, checkpoints, W&B exports, or historical results, so
the superseded v5 center runs cannot enter the v6 candidate count or ranking.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "tuning" / "all_loss_hpo_plan_v6.yaml"
DEFAULT_OUTPUT = ROOT / "reports" / "all_loss_hpo_professor_report_v6.md"

MODEL_ORDER = ("basic", "comic-s")
LOSS_ORDER = ("bce", "hill", "focal", "cb", "db", "dr", "asl", "apl", "ral", "mfm", "pgl")
EXPECTED_METRIC = {"name": "val_map_macro", "mode": "max"}
EXPECTED_SINGLE_RUNG = {"budgets": [20], "reduction_factor": 3}
EXPECTED_EARLY_STOPPING = {
    "enabled": True,
    "patience": 3,
    "min_delta": 1.0e-4,
    "check_finite": True,
    "reset_on_promotion": False,
}
EXPECTED_COMPUTE_PARAMETERS = {
    "data.dataloader_init_args.batch_size": 20,
    "trainer.accumulate_grad_batches": 1,
    "model.total_steps": 238020,
    "model.lr": 3.0e-5,
    "model.weight_decay": 1.0e-4,
    "model.warmup_ratio": 0.03,
}
EXPECTED_COMIC_S_PARAMETERS = {
    "model.lambda_m": 1.0,
    "model.lambda_b": 1.0,
    "model.htb_gamma": 2.0,
}
EXPECTED_VARIANT_COUNTS = {
    "bce": 4,
    "hill": 4,
    "focal": 2,
    "cb": 2,
    "db": 4,
    "dr": 2,
    "asl": 4,
    "apl": 4,
    "ral": 4,
    "mfm": 4,
    "pgl": 4,
}
TRAINING_CUTOFF_KST = "2026-09-03T23:59:59+09:00"
SUBMISSION_DEADLINE_KST = "2026-09-10T23:59:59+09:00"
OPERATIONAL_GPUS = tuple(str(index) for index in range(4, 8))
KST = timezone(timedelta(hours=9))


class ReportConfigurationError(ValueError):
    """Raised when the plan no longer matches the approved v6 contract."""


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReportConfigurationError(f"{name} must be a mapping")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ReportConfigurationError(f"{name} must be a sequence")
    return value


def _expect(actual: Any, expected: Any, name: str) -> None:
    if actual != expected:
        raise ReportConfigurationError(
            f"{name} must be {expected!r} for v6; got {actual!r}"
        )


def _value_text(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _parameter_text(parameters: Mapping[str, Any]) -> str:
    return ", ".join(
        f"`{name.removeprefix('model.loss_kwargs.').removeprefix('model.')}`={_value_text(value)}"
        for name, value in parameters.items()
    ) or "—"


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    rendered_headers = list(headers)
    lines = ["| " + " | ".join(rendered_headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in rendered_headers) + " |")
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def _load_and_validate_plan(plan_path: Path) -> tuple[Mapping[str, Any], int]:
    if not plan_path.is_file():
        raise ReportConfigurationError(f"v6 plan not found: {plan_path}")
    plan = _mapping(yaml.safe_load(plan_path.read_text(encoding="utf-8")), "plan")
    _expect(plan.get("schema_version"), 1, "schema_version")

    campaign = _mapping(plan.get("campaign"), "campaign")
    _expect(campaign.get("name"), "cxrlt-all-loss-grid-v6", "campaign.name")
    _expect(campaign.get("deadline_kst"), TRAINING_CUTOFF_KST, "campaign.deadline_kst")
    _expect(campaign.get("seed"), 42, "campaign.seed")
    _expect(campaign.get("metric"), EXPECTED_METRIC, "campaign.metric")
    _expect(campaign.get("candidate_scope"), "variants_only", "campaign.candidate_scope")
    if "baseline" in plan:
        raise ReportConfigurationError(
            "v6 must not import a baseline into its candidate ranking"
        )

    single_rung = dict(_mapping(plan.get("successive_halving"), "successive_halving"))
    _expect(single_rung, EXPECTED_SINGLE_RUNG, "successive_halving")
    early_stopping = dict(_mapping(plan.get("early_stopping"), "early_stopping"))
    _expect(early_stopping, EXPECTED_EARLY_STOPPING, "early_stopping")

    fixed = _mapping(plan.get("fixed_parameters"), "fixed_parameters")
    for name, expected in EXPECTED_COMPUTE_PARAMETERS.items():
        _expect(fixed.get(name), expected, f"fixed_parameters.{name}")
    comic_s_fixed = dict(_mapping(plan.get("comic_s_fixed_parameters"), "comic_s_fixed_parameters"))
    _expect(comic_s_fixed, EXPECTED_COMIC_S_PARAMETERS, "comic_s_fixed_parameters")

    losses = _mapping(plan.get("losses"), "losses")
    _expect(set(losses), set(LOSS_ORDER), "loss names")
    variant_total = 0
    for loss in LOSS_ORDER:
        spec = _mapping(losses[loss], f"losses.{loss}")
        default = _mapping(spec.get("default"), f"losses.{loss}.default")
        variants = _sequence(spec.get("variants"), f"losses.{loss}.variants")
        _expect(len(variants), EXPECTED_VARIANT_COUNTS[loss], f"losses.{loss}.variant count")
        for index, variant_value in enumerate(variants):
            variant = _mapping(variant_value, f"losses.{loss}.variants[{index}]")
            if dict(variant) == dict(default):
                raise ReportConfigurationError(
                    f"losses.{loss}.variants[{index}] duplicates the excluded default center"
                )
        variant_total += len(variants) * len(MODEL_ORDER)
    _expect(variant_total, 76, "fresh variant total")
    return plan, variant_total


def _parse_kst(value: str | None) -> datetime:
    if value is None:
        return datetime.now(KST)
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() != timedelta(hours=9):
        raise ReportConfigurationError("--generated-at-kst must carry the +09:00 offset")
    return parsed


def build_report(plan_path: Path, generated_kst: datetime) -> str:
    plan, variant_total = _load_and_validate_plan(plan_path)
    campaign = _mapping(plan["campaign"], "campaign")
    fixed = _mapping(plan["fixed_parameters"], "fixed_parameters")
    losses = _mapping(plan["losses"], "losses")
    plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    try:
        displayed_plan_path = plan_path.relative_to(ROOT)
    except ValueError:
        displayed_plan_path = plan_path

    grid_rows = []
    for loss in LOSS_ORDER:
        spec = _mapping(losses[loss], f"losses.{loss}")
        variants = _sequence(spec["variants"], f"losses.{loss}.variants")
        grid_rows.append(
            [
                loss,
                _parameter_text(_mapping(spec["default"], f"losses.{loss}.default")),
                "<br>".join(
                    _parameter_text(_mapping(row, f"losses.{loss}.variant"))
                    for row in variants
                ),
                _parameter_text(_mapping(spec.get("fixed", {}), f"losses.{loss}.fixed")),
                len(variants),
                2 * len(variants),
            ]
        )

    lines = [
        "# 전체 Loss Hyperparameter Tuning v6 실행 계획",
        "",
        f"> 생성 시각: {generated_kst:%Y-%m-%d %H:%M KST}  ",
        f"> 기준 캠페인: `{campaign['name']}` / seed `{campaign['seed']}`  ",
        f"> 학습 종료 목표: `{TRAINING_CUTOFF_KST}` / 제출 마감: `{SUBMISSION_DEADLINE_KST}`  ",
        "> 문서 상태: **실행 계획 — 학습·validation·test 결과를 포함하지 않음**",
        "",
        "## 1. 확정 실행 계약",
        "",
        "- 현재 v5의 98-trial 실행은 중단·supersede하고, v6를 별도 fresh namespace에서 시작한다.",
        "- v6 후보는 기존 탐색 기조와 variant 축을 유지한 **76개 variant만**이다. 기본값 center 22개는 다시 돌리지 않는다.",
        "- 각 후보의 hard cap은 **최대 20 epoch**다. 최대 5 epoch로 줄인 설정이 아니다.",
        "- `patience=3`, `min_delta=1e-4` early stopping을 적용하므로 개선이 멈추면 20 epoch 전에 종료될 수 있다.",
        "- Successive Halving은 사용하지 않는다. `budgets: [20]`은 단일 rung이며 `reduction_factor`는 schema 호환용이다.",
        "- 후보 선택에는 validation macro mAP(`val_map_macro`)만 사용하고, test는 winner 동결 전까지 닫아 둔다.",
        "- 물리 GPU `4–7` 네 장만 사용하고, W&B는 trial별 identity로 `online` 동기화한다.",
        "- physical batch는 20, gradient accumulation은 1, scheduler total steps는 238,020으로 고정한다.",
        "",
        "## 2. 기존 하이퍼파라미터 기조 유지",
        "",
        "- 공통 optimizer 기준은 `lr=3e-5`, `weight_decay=1e-4`, `warmup_ratio=0.03`을 유지한다. BCE variant만 원래 탐색축대로 lr/weight decay 조합을 덮어쓴다.",
        "- COMIC-S 고정값 `lambda_m=1`, `lambda_b=1`, `htb_gamma=2`도 유지한다.",
        "- loss별 default는 탐색축 검증용 reference로 plan에 남지만 candidate로 생성하거나 v6 ranking에 넣지 않는다.",
        "- v5에서 이미 시작했던 center의 checkpoint, validation score, W&B summary는 v6 결과에 합치지 않는다.",
        "",
        "## 3. Variant-only grid",
        "",
    ]
    lines.extend(
        _table(
            ["Loss", "제외된 center reference", "실행할 variants", "추가 고정값", "모델당", "2개 모델 합계"],
            grid_rows,
        )
    )
    lines.extend(
        [
            "",
            f"실행 합계는 **variant {variant_total}개**다. center reference 22개는 표에 탐색 기조 확인용으로만 표시하며 trial 합계에는 더하지 않는다.",
            "",
            "## 4. 학습·선택·종료 계약",
            "",
        ]
    )
    lines.extend(
        _table(
            ["항목", "v6 값", "해석"],
            [
                ["budget", "`[20]`", "후보별 단일 full-budget rung; 최대 20 epoch"],
                ["Successive Halving", "사용 안 함", "승격·탈락·promotion checkpoint 없음"],
                ["early stopping", "`patience=3`", "validation mAP 개선이 3회 연속 없으면 종료"],
                ["`min_delta`", "`0.0001`", "직전 best보다 0.0001보다 큰 증가만 개선으로 인정"],
                ["non-finite", "즉시 중단", "NaN/Inf metric을 정상 후보로 취급하지 않음"],
                ["selection", "`val_map_macro`, maximize", "test 및 보조 metric은 선택에 사용하지 않음"],
                ["checkpoint", "validation-best", "early stop 시 last가 아닌 최고 validation checkpoint 사용"],
            ],
        )
    )
    lines.extend(
        [
            "",
            "`20 epoch`는 반드시 20회를 모두 채우는 값이 아니라 상한이다. early stopping 조건이 먼저 충족되면 종료하고, 충족되지 않을 때만 20 epoch까지 진행한다. 정상적인 finite metric 흐름에서 `patience=3`에 의한 가장 이른 종료는 최초 best 이후 3회의 non-improvement가 누적되는 **4개 epoch 완료 후**다.",
            "",
            "## 5. 계산 자원과 로깅",
            "",
        ]
    )
    lines.extend(
        _table(
            ["항목", "v6 값", "비고"],
            [
                ["GPU workers", "`4,5,6,7`", "4개 독립 single-GPU queue worker"],
                ["physical batch", fixed["data.dataloader_init_args.batch_size"], "trial당 GPU micro-batch"],
                ["gradient accumulation", fixed["trainer.accumulate_grad_batches"], "유효 batch = 20"],
                ["scheduler total steps", f"{fixed['model.total_steps']:,}", "20-epoch hard cap 기준 cosine trajectory"],
                ["W&B", "enabled / `online` / force", "trial별 run identity; validation 기록 실시간 동기화"],
                ["training cutoff", "2026-09-03 23:59:59 KST", "9월 10일 제출 전에 결과 정리 기간 확보"],
            ],
        )
    )
    lines.extend(
        [
            "",
            f"early stopping을 전혀 고려하지 않은 계산량 상한은 **{variant_total} × 20 = {variant_total * 20:,} GPU-epochs**다. GPU 4–7에 완전히 균등 배분된다는 산술 가정에서는 GPU당 {variant_total * 20 / len(OPERATIONAL_GPUS):.0f} epoch다. 실제 종료 시각은 loss/model별 처리량과 early stopping 발생 시점에 좌우된다.",
            "",
            "## 6. v5 및 기존 center 격리",
            "",
            "- v5 캠페인은 v6에 의해 supersede되었고 실행은 중단한다. v5 state와 산출물은 삭제하지 않고 historical record로만 보존한다.",
            "- v6의 study/config digest, tuner state, output root, protocol name과 W&B run identity는 v6 전용 fresh namespace를 사용한다.",
            "- variant의 짧은 candidate ID 문자열은 v5와 겹칠 수 있지만, campaign-qualified state와 run identity가 다르므로 v5 실행을 resume하지 않는다.",
            "- v5의 center 22개와 이전 캠페인의 checkpoint·score·test metric은 v6 resume, incumbent, ranking 또는 결과 집계에 사용하지 않는다.",
            "- 이 생성기는 v6 plan 파일 하나만 읽으며 `save/`, evaluation 디렉터리, W&B export를 glob하거나 열지 않는다.",
            "- 실행 후 결과 보고서도 v6 manifest가 열거한 76개 variant ID만 읽어야 한다.",
            "",
            "## 7. 실행 전 확인사항",
            "",
            "- v5 프로세스가 종료되고 v6 전용 state/output 경로로 시작하는지 확인한다.",
            "- dry-run manifest가 정확히 76개 candidate를 만들고 default/center ID를 만들지 않는지 확인한다.",
            "- 모든 child command에 GPU 4–7, batch 20, GA 1, total steps 238,020이 전달되는지 확인한다.",
            "- `CXR_USE_WANDB=1`, `WANDB_MODE=online`, `WANDB_FORCE=true`와 trial별 W&B run identity를 확인한다.",
            "- HPO winner를 validation macro mAP로 동결하기 전에는 test 평가 job을 시작하지 않는다.",
            "",
            "## 8. 문서 provenance",
            "",
            f"- 유일한 입력 계획: `{displayed_plan_path}`",
            f"- 계획 SHA-256: `{plan_digest}`",
            "- 생성기: `scripts/build_all_loss_professor_report_v6.py`",
            "- 결과 입력: 없음",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--generated-at-kst",
        help="optional deterministic timestamp in YYYY-MM-DDTHH:MM+09:00 form",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    report = build_report(arguments.plan.resolve(), _parse_kst(arguments.generated_at_kst))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(report, encoding="utf-8")
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
