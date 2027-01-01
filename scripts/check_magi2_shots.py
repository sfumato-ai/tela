#!/usr/bin/env python3
"""Regression gate for MAGI-2 --shots option dispatch. Requires a tiny test checkpoint, FFmpeg and one reserved GPU.

Run against a fixture produced by the MAGI-2 L0 test checkpoint builder, not production weights.
No text encoder is supplied on purpose: this tests dispatch before expensive sampling, not video generation.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def check(cli, checkpoint, shots):
    if checkpoint.name != 'model.safetensors' or not 0 < checkpoint.stat().st_size < 256 * 1024**2:
        raise ValueError('pass a small, single-file MAGI-2 test checkpoint')
    board = json.loads(shots.read_text(encoding='utf-8'))
    if not isinstance(board, list) or len(board) < 2:
        raise ValueError('expected at least two independent shots')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        models = root / 'empty-models'
        models.mkdir()
        env = {**os.environ, 'TELA_MODELS': str(models)}
        base = [str(cli), '--offline', 'render', '--checkpoint', str(checkpoint), '--models', str(models),
                '--size', '720x1280', '--frames', '130', '--seed', '7', '--steps', '6', '--vram-budget', '256mb',
                '--ram-budget', '4gb', '--preview', 'off', '-o', str(root / 'no-output.mp4')]

        def invoke(args, expected_code, needle=None):
            run = subprocess.run(base + args, env=env, text=True, capture_output=True, timeout=35)
            if run.returncode != expected_code or (needle and needle not in run.stderr):
                raise RuntimeError(f'expected rc={expected_code}, stderr containing {needle!r}; '
                                   f'got rc={run.returncode}: {run.stderr.strip()}')
            return run.stdout

        plans = ['--shots', '@' + str(shots)]
        plan = json.loads(invoke(plans + ['--dry-run'], 0))
        if not plan['dry_run'] or plan['family'] != 'magi2' or plan['shots_count'] != len(board):
            raise AssertionError('dry run did not use the supplied MAGI-2 storyboard')
        expected = 'magi2: --text-encoder is required for render'
        invoke(['--prompt', board[0]['prompt']], 1, expected)
        invoke(plans, 1, expected)
        invalid = root / 'invalid-shots.json'
        invalid.write_text(json.dumps([board[0], {**board[1], 'last-frame': 'off'}]), encoding='utf-8')
        for flags in (['--dry-run'], []):
            invoke(['--shots', '@' + str(invalid), *flags], 1, "unknown option 'last-frame'")
        if (root / 'no-output.mp4').exists():
            raise AssertionError('negative test must not publish a video')
        print('PASS: MAGI-2 live single-shot and storyboard reach the same render boundary; '
              'dry and live reject an explicitly unsupported option in shot 2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cli', 'checkpoint', 'shots'):
        parser.add_argument(name, type=lambda x: Path(x).resolve(strict=True))
    args = parser.parse_args()
    check(args.cli, args.checkpoint, args.shots)
