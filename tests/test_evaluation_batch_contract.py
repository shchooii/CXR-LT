import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


class EvaluationBatchContractTests(unittest.TestCase):
    def test_launcher_passes_twenty_once_and_separates_output_and_wandb_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);checkpoint=directory/'model.ckpt';checkpoint.write_bytes(b'checkpoint')
            capture=directory/'args.txt'
            fake=directory/'python'
            fake.write_text('#!/bin/bash\ncase "$1" in\n*/check_environment.py) exit 0;;\nesac\nprintf "%s\\n" "$@" > "$CXR_CAPTURE_FILE"\nprintf "%s\\n" "$WANDB_RUN_ID" "$CXR_EVALUATION_BATCH_SIZE" >> "$CXR_CAPTURE_FILE"\n')
            fake.chmod(0o755)
            env=dict(os.environ,CXR_PYTHON=str(fake),CXR_DATA_DIR=tmp,CXR_EVAL_OUTPUT_ROOT=str(directory/'evaluations'),
                     CXR_CAPTURE_FILE=str(capture),CXR_USE_WANDB='1')
            for key in ('CXR_WANDB_CHECKPOINT_SHA256','WANDB_NAME','WANDB_TAGS'):
                env.pop(key,None)
            result=subprocess.run(['bash',str(ROOT/'eval_checkpoint.sh'),'basic','bce',str(checkpoint),'0','test',
                '--data.dataloader_init_args.batch_size=20'],env=env,cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            args=capture.read_text().splitlines()
            self.assertEqual(args.count('--data.dataloader_init_args.batch_size=20'),1)
            self.assertTrue(any(a.startswith('--trainer.default_root_dir=') and a.endswith('/batch_20') for a in args))
            self.assertTrue(args[-2].startswith('evaluation-test-basic-bce-') and args[-2].endswith('-b20'))
            self.assertEqual(args[-1],'20')

    def test_actual_loader_batch_recorded_and_mismatch_rejected(self):
        from callbacks.metrics_json_callback import write_evaluation_metrics
        with tempfile.TemporaryDirectory() as tmp:
            trainer=SimpleNamespace(is_global_zero=True,default_root_dir=tmp,callback_metrics={},
                                    datamodule=SimpleNamespace(dataloader_init_args={'batch_size':20}))
            with patch.dict(os.environ,{'CXR_EVALUATION_SPLIT':'test','CXR_EVALUATION_BATCH_SIZE':'20'}):
                path=write_evaluation_metrics(trainer,'test')
                self.assertEqual(json.loads(path.read_text())['evaluation_batch_size'],20)
                trainer.datamodule.dataloader_init_args['batch_size']=4
                with self.assertRaisesRegex(ValueError,'Actual evaluation batch'):
                    write_evaluation_metrics(trainer,'test')


if __name__=='__main__':unittest.main()
