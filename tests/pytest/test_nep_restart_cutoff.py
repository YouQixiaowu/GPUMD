"""Executable checks for the optional smooth_cutoff record in nep.restart."""

import shutil
import subprocess

import pytest

from conftest import TRAINING_DIR

pytestmark = pytest.mark.fast


def run(directory, nep_command, options=''):
    directory.mkdir(exist_ok=True)
    shutil.copyfile(TRAINING_DIR / 'train.xyz', directory / 'train.xyz')
    (directory / 'nep.in').write_text(
        'type 3 Ba Ti O\ncutoff 6 4\nzbl 1.5\npopulation 10\ngeneration 2\n'
        'output_interval 1\nseed 1\nnep_compile off\n' + options
    )
    return subprocess.run([nep_command], cwd=directory, capture_output=True, text=True)


@pytest.mark.parametrize('order, import_scaler', [(2, False), (3, False), (4, False), (3, True)])
def test_resume_inherits_cutoff(tmp_path, nep_command, order, import_scaler):
    """Both ways of resuming the same checkpoint must give the same seeded training run."""
    original = tmp_path / 'original'
    setting = f'smooth_cutoff {order}\n'
    result = run(original, nep_command, setting)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (original / 'nep.restart').read_text().startswith('nep_restart\n' + setting)

    explicit, inherited = tmp_path / 'explicit', tmp_path / 'inherited'
    for directory in (explicit, inherited):
        directory.mkdir()
        shutil.copyfile(original / 'nep.restart', directory / 'nep.restart')
        options = setting if directory == explicit else ''
        if import_scaler:
            shutil.copyfile(original / 'nep.txt', directory / 'nep.txt')
            options += 'import_q_scaler 1\n'
        result = run(directory, nep_command, options)
        assert result.returncode == 0, result.stdout + result.stderr
    assert f'Inherited smooth_cutoff = {order} from nep.restart.' in result.stdout
    assert setting in (inherited / 'nep.txt').read_text()
    for name in ('loss.out', 'nep.txt', 'nep.restart'):
        assert (inherited / name).read_bytes() == (explicit / name).read_bytes(), name


@pytest.mark.parametrize('order', [1, 2])
def test_conflicting_order_preserves_checkpoint(tmp_path, nep_command, order):
    result = run(tmp_path, nep_command, 'smooth_cutoff 3\n')
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = tmp_path / 'nep.restart'
    saved = checkpoint.read_bytes()
    result = run(tmp_path, nep_command, f'smooth_cutoff {order}\n')
    assert result.returncode != 0
    assert 'nep.restart: smooth_cutoff 3' in result.stderr
    assert f'smooth_cutoff {order} in nep.in' in result.stderr
    assert checkpoint.read_bytes() == saved


@pytest.mark.parametrize('order', ['', '0', '5', '3.5'])
def test_invalid_restart_order(tmp_path, nep_command, order):
    (tmp_path / 'nep.restart').write_text(f'nep_restart\nsmooth_cutoff {order}\n')
    result = run(tmp_path, nep_command)
    assert result.returncode != 0
    assert 'nep.restart: invalid smooth_cutoff' in result.stderr


@pytest.mark.parametrize('setting', ['', 'smooth_cutoff 3\n'])
def test_untagged_restart_warns_and_uses_input(tmp_path, nep_command, setting):
    result = run(tmp_path, nep_command, setting)
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = tmp_path / 'nep.restart'
    if setting:
        checkpoint.write_text(checkpoint.read_text().replace(setting, ''))
    assert checkpoint.read_text().startswith('nep_restart\nenergy_reference ')
    result = run(tmp_path, nep_command, setting)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('Warning: nep.restart does not record smooth_cutoff') == 1
    assert checkpoint.read_text().startswith('nep_restart\n' + setting + 'energy_reference ')
