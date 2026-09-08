import os
import sys
import uuid
from pathlib import Path

import torch
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.callbacks import ModelCheckpoint
from callbacks.metrics_json_callback import write_evaluation_metrics
from model.cxr_model import CxrModel
from model.cxr_model_comic_s import CxrModelCOMICS
from dataset.cxr_datamodule import CxrDataModule


MODEL_ALIASES = {
    "baseline": "basic",
    "comic_s": "comic-s",
}
MODEL_CLASSES = {
    "basic": CxrModel,
    "comic-s": CxrModelCOMICS,
}


def _save_checkpoint_atomically(trainer, destination):
    """Save a checkpoint beside its target and publish it with one rename."""
    destination = Path(destination).expanduser().resolve()
    exists = destination.exists() if trainer.is_global_zero else False
    exists = trainer.strategy.broadcast(exists, src=0)
    if exists:
        raise FileExistsError(
            f"refusing to overwrite calibrated checkpoint: {destination}"
        )
    if trainer.is_global_zero:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.tmp.ckpt"
        )
        temporary_name = str(temporary)
    else:
        temporary_name = ""
    temporary_name = trainer.strategy.broadcast(temporary_name, src=0)
    temporary = Path(temporary_name)
    trainer.strategy.barrier("prepare_calibrated_checkpoint")
    try:
        trainer.save_checkpoint(str(temporary))
        trainer.strategy.barrier("save_calibrated_checkpoint")
        if trainer.is_global_zero:
            os.replace(temporary, destination)
        trainer.strategy.barrier("publish_calibrated_checkpoint")
    finally:
        if trainer.is_global_zero:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return destination

class MyLightningCLI(LightningCLI):
    def before_fit(self):
        checkpoint_dir = Path(self.trainer.default_root_dir) / "checkpoints"
        for callback in self.trainer.callbacks:
            if isinstance(callback, ModelCheckpoint) and callback.dirpath is None:
                callback.dirpath = str(checkpoint_dir)
                print(f"[CHECKPOINTS] {checkpoint_dir}")

def cli_main():
    torch.set_float32_matmul_precision('high')
    model_name = "basic"
    if len(sys.argv) > 1:
        requested_model = MODEL_ALIASES.get(sys.argv[1], sys.argv[1])
        if requested_model in MODEL_CLASSES:
            sys.argv.pop(1)
            model_name = requested_model
    command = sys.argv[1] if len(sys.argv) > 1 else None

    # Evaluation loads every model parameter from the checkpoint, so creating a
    # second set of ImageNet weights is unnecessary and can fail on offline nodes.
    if command in {"validate", "test"}:
        os.environ["CXR_DISABLE_PRETRAINED"] = "1"

    cli = MyLightningCLI(
        MODEL_CLASSES[model_name],
        CxrDataModule,
        save_config_callback=None,
    )

    calibrated_checkpoint = None
    if command == "validate":
        tuned_path = os.environ.get("CXR_TUNED_CHECKPOINT_OUT")
        if tuned_path:
            calibrated_checkpoint = _save_checkpoint_atomically(
                cli.trainer, tuned_path
            )
            if cli.trainer.is_global_zero:
                print(
                    "[VAL-THRESHOLD] calibrated checkpoint saved: "
                    f"{calibrated_checkpoint}"
                )

    if command in {"validate", "test"}:
        metrics_path = write_evaluation_metrics(
            cli.trainer,
            command,
            calibrated_checkpoint=calibrated_checkpoint,
        )
        if metrics_path is not None:
            print(f"[EVAL-METRICS] {metrics_path}")

    # Test-set access must always be an explicit final-evaluation decision.
    auto_test = os.environ.get("CXR_AUTO_TEST", "0").strip().lower()
    auto_test = auto_test not in {"0", "false", "no", "off"}
    if command == "fit" and auto_test:
        checkpoint_callback = cli.trainer.checkpoint_callback
        best_path = getattr(checkpoint_callback, "best_model_path", "")
        print(f"[AUTO-TEST] checkpoint: {best_path or 'current model'}")
        cli.trainer.test(
            model=cli.model,
            datamodule=cli.datamodule,
            ckpt_path=best_path or None,
        )
    elif command == "fit":
        print("[AUTO-TEST] skipped because CXR_AUTO_TEST=0")

if __name__ == "__main__":
    cli_main()
