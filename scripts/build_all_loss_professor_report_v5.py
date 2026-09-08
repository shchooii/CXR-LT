#!/usr/bin/env python3
"""Build the pre-execution professor report for the all-loss v5 campaign.

This builder intentionally reads only the v5 plan.  It does not discover,
load, aggregate, or summarize any training/evaluation result, so historical
v4 artifacts cannot leak into the v5 planning document through a broad glob.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "tuning" / "all_loss_hpo_plan_v5.yaml"
DEFAULT_OUTPUT = ROOT / "reports" / "all_loss_hpo_professor_report_v5.md"

MODEL_ORDER = ("basic", "comic-s")
LOSS_ORDER = ("bce", "hill", "focal", "cb", "db", "dr", "asl", "apl", "ral", "mfm", "pgl")
EXPECTED_METRIC = {"name": "val_map_macro", "mode": "max"}
EXPECTED_SINGLE_RUNG = {"budgets": [20], "reduction_factor": 3}
EXPECTED_EARLY_STOPPING = {
    "enabled": True,
    "patience": 5,
    "min_delta": 1.0e-4,
    "check_finite": True,
    "reset_on_promotion": False,
}
EXPECTED_COMPUTE_PARAMETERS = {
    "data.dataloader_init_args.batch_size": 20,
    "trainer.accumulate_grad_batches": 1,
    "model.total_steps": 238020,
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
OPERATIONAL_GPUS = tuple(str(index) for index in range(4, 8))
KST = timezone(timedelta(hours=9))


class ReportConfigurationError(ValueError):
    """Raised when the plan no longer matches the approved v5 contract."""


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
            f"{name} must be {expected!r} for v5; got {actual!r}"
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
        raise ReportConfigurationError(f"v5 plan not found: {plan_path}")
    plan = _mapping(yaml.safe_load(plan_path.read_text(encoding="utf-8")), "plan")
    _expect(plan.get("schema_version"), 1, "schema_version")

    campaign = _mapping(plan.get("campaign"), "campaign")
    _expect(campaign.get("name"), "cxrlt-all-loss-grid-v5", "campaign.name")
    _expect(campaign.get("seed"), 42, "campaign.seed")
    _expect(campaign.get("metric"), EXPECTED_METRIC, "campaign.metric")
    _expect(
        campaign.get("deadline_kst"),
        "2026-09-20T23:59:59+09:00",
        "campaign.deadline_kst",
    )
    if "baseline" in plan:
        raise ReportConfigurationError(
            "v5 must not define an imported baseline; all 22 centers are fresh"
        )

    single_rung = dict(_mapping(plan.get("successive_halving"), "successive_halving"))
    _expect(single_rung, EXPECTED_SINGLE_RUNG, "successive_halving")
    early_stopping = dict(_mapping(plan.get("early_stopping"), "early_stopping"))
    _expect(early_stopping, EXPECTED_EARLY_STOPPING, "early_stopping")

    fixed = _mapping(plan.get("fixed_parameters"), "fixed_parameters")
    for name, expected in EXPECTED_COMPUTE_PARAMETERS.items():
        _expect(fixed.get(name), expected, f"fixed_parameters.{name}")

    losses = _mapping(plan.get("losses"), "losses")
    _expect(set(losses), set(LOSS_ORDER), "loss names")
    variant_total = 0
    for loss in LOSS_ORDER:
        spec = _mapping(losses[loss], f"losses.{loss}")
        _mapping(spec.get("default"), f"losses.{loss}.default")
        variants = _sequence(spec.get("variants"), f"losses.{loss}.variants")
        _expect(len(variants), EXPECTED_VARIANT_COUNTS[loss], f"losses.{loss}.variant count")
        for index, variant in enumerate(variants):
            _mapping(variant, f"losses.{loss}.variants[{index}]")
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
    center_total = len(MODEL_ORDER) * len(LOSS_ORDER)
    trial_total = center_total + variant_total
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
                f"1 + {len(variants)}",
                2 * (1 + len(variants)),
            ]
        )

    lines = [
        "# 전체 Loss Hyperparameter Tuning v5 실행 전 계획",
        "",
        f"> 생성 시각: {generated_kst:%Y-%m-%d %H:%M KST}  ",
        f"> 기준 캠페인: `{campaign['name']}` / seed `{campaign['seed']}` / deadline `{campaign['deadline_kst']}`  ",
        "> 문서 상태: **실행 전 계획 — 학습·validation·test 결과를 포함하지 않음**",
        "",
        "## 1. 확정된 변경사항",
        "",
        "- v4의 `2 → 6 epoch` Successive Halving과 기존 실행 재사용을 폐기한다.",
        "- v5는 모든 후보를 **새 실행**으로 시작한다. 기본값 중심점 22개와 변형 76개, 총 **98개 trial**이다.",
        "- 각 trial은 단일 full-budget rung에서 최대 20 epoch까지 학습하고, `patience=5`, `min_delta=1e-4` early stopping을 적용한다.",
        "- 후보 선택에는 validation macro mAP(`val_map_macro`)만 사용한다. test는 HPO winner가 동결되기 전에는 사용하지 않는다.",
        "- 물리 GPU `4–7` 네 장만 독립 worker로 사용하며, GPU당 한 trial만 실행한다.",
        "- physical batch는 20, gradient accumulation은 1로 두어 유효 batch도 20으로 고정한다. batch 24는 OOM이었고, batch 20은 22보다 빠르면서 VRAM 여유가 컸다.",
        "- W&B logging은 `online`으로 강제한다. trial별 run identity를 사용하고, 로컬 state·manifest도 재시작과 provenance를 위해 함께 보존한다.",
        "",
        "## 2. 후보 선택과 데이터 경계",
        "",
        "- 각 model/loss study 안에서 epoch별 `val_map_macro` 최고 checkpoint를 보존하고, 그 validation-best score로 후보를 비교한다.",
        "- early stopping이 발생해도 비교 대상은 종료 시점의 `last.ckpt`가 아니라 해당 trial의 validation-best checkpoint다.",
        "- test metric, 과거 v4 test 결과, W&B dashboard의 수동 관찰값은 후보 선택 기준이 아니다.",
        "- 22개 study(Basic 11 + COMIC-S 11)는 서로 독립적이며 Basic과 COMIC-S에 같은 loss grid를 적용한다.",
        "",
        "## 3. Fresh grid 구성",
        "",
    ]
    lines.extend(
        _table(
            ["Loss", "Fresh center", "Fresh variants", "추가 고정값", "모델당 trial", "2개 모델 합계"],
            grid_rows,
        )
    )
    lines.extend(
        [
            "",
            f"합계는 fresh center **{center_total}개** + fresh variant **{variant_total}개** = **{trial_total}개**다. 모든 center도 v5 설정으로 다시 학습하므로 과거 기본값 checkpoint는 incumbent로 주입하지 않는다.",
            "",
            "## 4. 학습·종료 계약",
            "",
        ]
    )
    lines.extend(
        _table(
            ["항목", "v5 값", "해석"],
            [
                ["budget", "`[20]`", "후보별 단일 full-budget rung; 최대 20 epoch"],
                ["Successive Halving", "사용 안 함", "승격·탈락·checkpoint promotion 없음"],
                ["`reduction_factor`", "`3`", "`tune.py` schema 호환용이며 단일 rung에서는 사용되지 않음"],
                ["early stopping", "`patience=5`", "validation mAP의 충분한 개선이 5회 연속 없으면 종료"],
                ["`min_delta`", "`0.0001`", "이 값 이상의 증가만 개선으로 인정"],
                ["non-finite", "즉시 중단", "NaN/Inf metric을 정상 후보로 취급하지 않음"],
                ["selection", "`val_map_macro`, maximize", "test와 다른 보조 metric은 선택에 사용하지 않음"],
            ],
        )
    )
    lines.extend(
        [
            "",
            "`budgets: [20]`은 20 epoch를 강제로 모두 채운다는 뜻이 아니라 hard cap을 뜻한다. 정상 trial은 early stopping이 먼저 충족되면 종료되고, 충족되지 않으면 20 epoch에서 종료된다.",
            "",
            "## 5. 계산 자원과 scheduler",
            "",
        ]
    )
    lines.extend(
        _table(
            ["항목", "v5 값", "비고"],
            [
                ["GPU workers", "`4,5,6,7`", "4개 독립 single-GPU queue worker"],
                ["physical batch", fixed["data.dataloader_init_args.batch_size"], "trial당 GPU micro-batch"],
                ["gradient accumulation", fixed["trainer.accumulate_grad_batches"], "유효 batch = 20"],
                ["scheduler total steps", f"{fixed['model.total_steps']:,}", "20-epoch hard cap 기준 cosine trajectory"],
                ["W&B", "enabled / `online` / force", "trial별 identity로 실시간 기록; selection source는 validation record"],
            ],
        )
    )
    lines.extend(
        [
            "",
            f"최대 계산량은 early stopping을 전혀 고려하지 않은 산술 상한으로 **{trial_total} × 20 = {trial_total * 20:,} GPU-epochs**다. GPU 4–7에 완전히 균등 분배된다는 이상적 가정만 두면 GPU당 평균 {trial_total * 20 / len(OPERATIONAL_GPUS):.1f} epoch이며, 실제 wall-clock 완료 시각은 loss/model별 처리량, early stopping, I/O와 재시작에 좌우되므로 이 실행 전 문서에서 결과처럼 단정하지 않는다.",
            "",
            "## 6. v4 및 과거 결과 격리",
            "",
            "- `all-loss-grid-v4` state, checkpoint, summary, test metric과 이전 기본값 22개는 **historical reference only**다.",
            "- v5 tuner state와 output root는 새 namespace를 사용하며, v4 state resume·checkpoint continuation·incumbent score import를 허용하지 않는다.",
            "- 과거 결과는 탐색 범위의 배경 설명에는 사용할 수 있지만 v5 후보 수, validation ranking 또는 최종 논문 결과에 합산하지 않는다.",
            "- 이 생성기는 v5 plan 파일 한 개만 읽는다. `save/`, evaluation 디렉터리, W&B export를 glob하거나 열지 않는다.",
            "- 실행 후 결과 보고서는 v5 manifest가 명시적으로 열거한 trial만 읽도록 별도 생성해야 하며, `checkpoint_*` 같은 광범위 glob으로 test 결과를 수집하면 안 된다.",
            "",
            "## 7. 실행 전 확인사항",
            "",
            "- 기존 v4 프로세스를 종료한 뒤 v5 전용 state/output 경로가 비어 있거나 명시적으로 새 경로인지 확인한다.",
            "- GPU 4–7에만 각 하나의 worker가 배정되고 모든 trial command에 batch 20/GA 1/total steps 238,020이 전달되는지 dry-run manifest로 확인한다.",
            "- `CXR_USE_WANDB=1`, `WANDB_MODE=online`, `WANDB_FORCE=true`와 W&B 인증·project/group 설정을 실제 launch 전에 확인한다.",
            "- 여러 child가 같은 W&B run을 공유하지 않도록 global `WANDB_RUN_ID`를 설정하지 않고 trial별 identity를 사용한다.",
            "- 98개 candidate ID가 모두 fresh이며 과거 checkpoint resume 인자가 없는지 확인한다.",
            "- HPO 종료 전에는 test 평가 job을 시작하지 않는다.",
            "",
            "## 8. 문서 provenance",
            "",
            f"- 유일한 입력 계획: `{displayed_plan_path}`",
            f"- 계획 SHA-256: `{plan_digest}`",
            "- 생성기: `scripts/build_all_loss_professor_report_v5.py`",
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
