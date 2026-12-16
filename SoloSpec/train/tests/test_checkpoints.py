# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from solospec_train import train as trainer
from solospec_train.train import restore_metrics, save_checkpoint, training_output


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'run'
        self.output.mkdir()
        self.config = SimpleNamespace(output_dir=self.output, resume=None)
        self.optimizer = Mock()
        self.optimizer.state_dict.return_value = {
            'state': {0: {'moment': torch.tensor([3.0])}}, 'param_groups': [{'params': [0]}],
        }
        self.model = Mock()
        self.model.save_pretrained.side_effect = self.write_adapter

    @staticmethod
    def write_adapter(path):
        path = Path(path)
        path.mkdir(exist_ok=True)
        (path / 'adapter_model.safetensors').write_bytes(b'adapter')

    def save(self, step):
        save_checkpoint(self.model, self.optimizer, self.output, step)

    def test_interrupted_save_keeps_last_checkpoint(self):
        self.save(5)
        def interrupt(data, path):
            Path(path).write_bytes(b'partial')
            raise OSError('disk full')
        with patch('solospec_train.train.torch.save', side_effect=interrupt):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.save(6)
        self.assertEqual(list(self.output.iterdir()), [self.output / 'step_5'])
        state = torch.load(self.output / 'step_5/trainer_state.pt', weights_only=True)
        self.assertEqual(state['step'], 5)
        self.assertEqual(state['optimizer']['state'][0]['moment'].item(), 3.0)

    def test_publication_retires_only_older_optimizer_files(self):
        self.save(5)
        outside = self.root / 'separate'
        outside.mkdir()
        (outside / 'trainer_state.pt').write_bytes(b'other run')
        (self.output / 'step_4').symlink_to(outside, target_is_directory=True)
        self.save(6)
        self.assertTrue((self.output / 'step_5/adapter_model.safetensors').is_file())
        self.assertFalse((self.output / 'step_5/trainer_state.pt').exists())
        self.assertEqual((outside / 'trainer_state.pt').read_bytes(), b'other run')
        for step in (6, 1):
            with self.subTest(step=step), self.assertRaises(FileExistsError):
                self.save(step)
        self.assertTrue((self.output / 'step_6/trainer_state.pt').is_file())

    def test_output_reuse_and_resume(self):
        with training_output(self.config, 0, 1):
            with self.assertRaisesRegex(RuntimeError, 'Another trainer'):
                with training_output(self.config, 0, 1):
                    self.fail('A second writer acquired the output directory')
            self.save(5)
        with self.assertRaisesRegex(RuntimeError, 'fresh output_dir'):
            with training_output(self.config, 0, 1):
                self.fail('An independent run reused the checkpoint directory')
        self.config.resume = self.output / 'step_5'
        with training_output(self.config, 0, 1):
            self.save(6)
        with self.assertRaisesRegex(RuntimeError, 'latest checkpoint'):
            with training_output(self.config, 0, 1):
                self.fail('An older checkpoint replaced a newer run')
        self.config.output_dir = self.root / 'continued'
        self.config.resume = self.output / 'step_6'
        with training_output(self.config, 0, 1):
            self.assertTrue(self.config.output_dir.is_dir())

    def test_incomplete_legacy_save_preserves_files_and_identifies_recovery(self):
        self.save(5)
        complete = self.output / 'step_5'
        partial = self.output / 'step_6'
        self.write_adapter(partial)     # public trainer wrote the adapter into its final path first
        old_state = (complete / 'trainer_state.pt').read_bytes()
        malformed = io.BytesIO()
        torch.save({'step': 6, 'optimizer': {}}, malformed)
        for interrupted_state in (None, old_state[:64], malformed.getvalue()):
            if interrupted_state is not None:
                (partial / 'trainer_state.pt').write_bytes(interrupted_state)
            for requested in (partial, complete):
                self.config.resume = requested
                with self.subTest(state=interrupted_state, requested=requested):
                    with self.assertRaisesRegex(RuntimeError, 'step_6.*resume=.*step_5.*fresh output_dir'):
                        with training_output(self.config, 0, 1):
                            self.fail('Partial legacy save allowed an in-place restart')
            if interrupted_state is None:
                self.assertFalse((partial / 'trainer_state.pt').exists())
            else:
                self.assertEqual((partial / 'trainer_state.pt').read_bytes(), interrupted_state)
            self.assertEqual((partial / 'adapter_model.safetensors').read_bytes(), b'adapter')
            self.assertEqual((complete / 'trainer_state.pt').read_bytes(), old_state)

        # A preemption during pruning can leave two *complete* optimizer files.
        torch.save({'step': 6, 'optimizer': self.optimizer.state_dict()}, partial / 'trainer_state.pt')
        self.config.resume = partial
        with training_output(self.config, 0, 1):
            pass

    def test_checkpoints_flush_metrics_and_skips_before_an_interruption(self):
        config = SimpleNamespace(output_dir=self.output, resume=None, model='fixture', seed=1,
                                 slots_per_gpu=1, blocks_per_step=1, data=[], think_prob=0., max_prompt_len=8,
                                 lr=.1, weight_decay=0., start_step=0, total_steps=6, run_steps=None,
                                 log_every=5, save_every=3)
        param = torch.nn.Parameter(torch.ones(1))
        slots = SimpleNamespace(refill=lambda *args: 1)
        stats = {'el': 1., 'ce': 1., 'accept_len': 1, 'blocks': 1, 'tokens': 1}

        def interrupt_after_save(model, optimizer, output, step):
            save_checkpoint(model, optimizer, output, step)
            if step == 3 and config.resume is None:
                raise InterruptedError('after checkpoint')

        def update(optimizer, params, cfg, step, world):
            return .1, float('nan') if step == 2 else 1.

        with patch.multiple(trainer,
                            load_model=Mock(return_value=(None, self.model, SimpleNamespace(eos_id=0), [param])),
                            Slots=Mock(return_value=slots), PromptStream=Mock(),
                            training_step=Mock(return_value=stats), optimizer_step=update,
                            save_checkpoint=interrupt_after_save), \
             patch.object(torch.optim, 'AdamW', return_value=self.optimizer), \
             patch.object(torch.cuda, 'max_memory_allocated', return_value=0):
            with self.assertRaisesRegex(InterruptedError, 'after checkpoint'):
                trainer.train(config, 0, 1, torch.device('cpu'))
            config.resume = self.output / 'step_3'
            trainer.train(config, 0, 1, torch.device('cpu'))
        records = [json.loads(line) for line in (self.output / 'metrics.jsonl').read_bytes().splitlines()]
        self.assertEqual([row['step'] for row in records], [1, 3, 4, 5, 6])
        self.assertEqual([row['skipped_updates'] for row in records], [0, 1, 0, 0, 0])
        self.assertEqual(sum(row['blocks'] for row in records), 6)

    def test_resume_preserves_post_checkpoint_and_partial_records(self):
        path = self.output / 'metrics.jsonl'
        retained = b'{"step": 1}\n{"step": 2}\n'
        tail = b'{"step": 3}\n{"step":'
        path.write_bytes(retained + tail)
        restore_metrics(self.output, 2)
        restore_metrics(self.output, 2)
        self.assertEqual(path.read_bytes(), retained)
        self.assertEqual([p.read_bytes() for p in self.output.glob('metrics-rolled-back-*.log')], [tail])

    def test_resume_reinstates_a_missing_final_newline(self):
        path = self.output / 'metrics.jsonl'
        path.write_bytes(b'{"step": 2}')
        restore_metrics(self.output, 2)
        self.assertEqual(path.read_bytes(), b'{"step": 2}\n')

    def test_resume_normalizes_retained_legacy_nonfinite_values_and_archives_raw_bytes(self):
        path = self.output / 'metrics.jsonl'
        unchanged = b'{"step":1, "annotation": "NaN"}\n'
        earlier = b'{"step":2,"el":NaN,"ce":Infinity,"grad_norm":-Infinity}\n'
        superseded = b'{"step":4,"el":1.5}\n'
        later = b'{"step":3,"grad_norm":Infinity}'
        path.write_bytes(unchanged + earlier + superseded + later)
        restore_metrics(self.output, 3)
        restore_metrics(self.output, 3)
        clean = path.read_bytes()
        self.assertTrue(clean.startswith(unchanged) and clean.endswith(b'\n'))
        def fail_constant(value):
            self.fail(f'Strict JSON contains {value}')
        self.assertEqual([json.loads(line, parse_constant=fail_constant) for line in clean.splitlines()], [
            {'step': 1, 'annotation': 'NaN'}, {'step': 2, 'el': None, 'ce': None, 'grad_norm': None},
            {'step': 3, 'grad_norm': None}])
        archives = list(self.output.glob('metrics-rolled-back-*.log'))
        self.assertEqual([p.read_bytes() for p in archives], [earlier + superseded + later])

    def test_resume_migrates_nonfinite_values_even_without_any_rollback(self):
        path = self.output / 'metrics.jsonl'
        raw = b'{"step":2,"grad_norm":NaN}\n'
        path.write_bytes(raw)
        restore_metrics(self.output, 2)
        self.assertEqual(json.loads(path.read_bytes()), {'step': 2, 'grad_norm': None})
        self.assertEqual([p.read_bytes() for p in self.output.glob('metrics-rolled-back-*.log')], [raw])

    def test_resume_recovers_overlapping_attempts_from_older_trainers(self):
        path = self.output / 'metrics.jsonl'
        kept = [b'{"step":1}\n', b'{"step":3,"attempt":2}\n', b'{"step":4}\n']
        obsolete = [b'{"step":3,"attempt":1}\n', b'{"step":6,"attempt":1}\n']
        partial = b'{"step":'
        path.write_bytes(kept[0] + b''.join(obsolete) + b''.join(kept[1:]) + partial)
        restore_metrics(self.output, 4)
        restore_metrics(self.output, 4)
        self.assertEqual(path.read_bytes(), b''.join(kept))
        archives = list(self.output.glob('metrics-rolled-back-*.log'))
        self.assertEqual([p.read_bytes() for p in archives], [b''.join(obsolete) + partial])

    def test_failed_archive_leaves_the_complete_metrics(self):
        path = self.output / 'metrics.jsonl'
        original = b'{"step": 1}\n{"step": 2}\n'
        path.write_bytes(original)
        with patch('solospec_train.train.shutil.copyfileobj', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                restore_metrics(self.output, 1)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(self.output.glob('metrics-rolled-back-*.log')))
