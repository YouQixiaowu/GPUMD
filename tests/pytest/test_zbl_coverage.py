"""Check the effective ZBL range against the neighbors used by NEP."""

import shutil
import subprocess

import pytest

from conftest import TRAINING_DIR
from input_validation_helpers import assert_rejected_input
from spin_fixtures import FIXTURE as SPIN_FIXTURES

pytestmark = pytest.mark.fast

# Universal ZBL screening coefficients, also used in the flexible pair blocks.
SCREENING = '0.18175 3.1998 0.50986 0.94229 0.28022 0.4029 0.02817 0.20162'


def write_al_dimer(directory, angular, zbl):
    """Zero network weights isolate the Al-Al ZBL interaction at 3.001 A."""
    (directory / 'model.xyz').write_text(
        '2\npbc="T T T" Lattice="15 0 0 0 15 0 0 0 15" Properties=species:S:1:pos:R:3\n'
        'Al 0 0 0\nAl 3.001 0 0\n'
    )
    model = (
        f'nep 1 Al\nformat_version 1\nmodel nep\nzbl {zbl}\n'
        f'cutoff 6 {angular} 100 100\nsmooth_cutoff 3\n'
        'n_max 1 1\nbasis_size 1 1\nl_max 2 0 0\nann 1 0\nenergy_reference 0\n'
        '@ parameters 17\n' + '0 ' * 17 + '\n@ q_scaler 6\n1 1 1 1 1 1\n'
    )
    if zbl == '0 0':
        model += f'@ zbl_parameters 10\n2 4 {SCREENING}\n'
    (directory / 'nep.txt').write_text(model)


@pytest.mark.parametrize('zbl', ['2 4', '2 4 1', '0 0'], ids=['fixed', 'typewise', 'flexible'])
def test_uncovered_zbl_rejected_before_hessian(tmp_path, gpumd_command, zbl):
    # With factor 1, even the typewise Al-Al radius (3.01334 A) exceeds 3 A.
    write_al_dimer(tmp_path, 3, zbl)
    assert_rejected_input(
        tmp_path, gpumd_command, 'potential nep.txt\ncompute_hessian analytic\n',
        'ZBL outer cutoff', {},
    )


def test_spin_md_checks_radial_neighbors(tmp_path, gpumd_command):
    model = (SPIN_FIXTURES / 'c3l2s2_fege.nep').read_text()
    (tmp_path / 'nep.txt').write_text(model.replace('model nep_spin\n', 'model nep_spin\nzbl 1 7\n'))
    assert_rejected_input(
        tmp_path, gpumd_command, 'potential nep.txt\n', 'exceeds the radial cutoff',
        {'model.xyz': SPIN_FIXTURES / 'model_large_box.xyz'},
    )


@pytest.mark.parametrize(
    'angular, zbl, expected_fx', [(4, '2 4', -0.49785128), (3, '2 4 0.7', 0)],
    ids=['fixed-at-limit', 'typewise-capped'],
)
def test_covered_zbl_force(tmp_path, gpumd_command, angular, zbl, expected_fx):
    # d[ZBL(r) * C3((r-2)/2)]/dr at 3.001 A for the fixed cutoff.
    # With factor 0.7 the effective cutoff is only 2.109338 A.
    write_al_dimer(tmp_path, angular, zbl)
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\nvelocity 1\nensemble nve\ntime_step 0\n'
        'dump_xyz 1 dump.xyz precision double force\nrun 1\n'
    )
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = (tmp_path / 'dump.xyz').read_text().splitlines()[2:]
    assert [float(row.split()[4]) for row in rows] == pytest.approx(
        [expected_fx, -expected_fx], abs=2e-6
    )


@pytest.mark.parametrize(
    'mixed_outer, bad_pair',
    [(None, 'Ba-Ba'), (3.501, 'Ba-Ti'), (3.5, None)],
    ids=['fixed', 'flexible-too-long', 'flexible-at-pair-limit'],
)
def test_training_zbl_pair_coverage(tmp_path, nep_command, mixed_outer, bad_pair):
    shutil.copyfile(TRAINING_DIR / 'train.xyz', tmp_path / 'train.xyz')
    (tmp_path / 'nep.in').write_text(
        'type 3 Ba Ti O\ncutoff 6 3 6 4 6 4\nzbl 4\n'
        'population 10\ngeneration 2\noutput_interval 1\nseed 1\nnep_compile off\n'
    )
    if mixed_outer is not None:
        # Ba-Ti has angular cutoff (3 + 4) / 2. The global 4 A is ignored for flexible ZBL.
        (tmp_path / 'zbl.in').write_text(
            ''.join(f'1 {outer} {SCREENING}\n' for outer in (3, mixed_outer, 2, 2, 2, 2))
        )
    result = subprocess.run(
        [nep_command], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    if bad_pair is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (tmp_path / 'nep.txt').is_file()
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert 'ZBL outer cutoff' in result.stderr and bad_pair in result.stderr
        assert not (tmp_path / 'nep.txt').exists()


def test_flexible_zbl_capacity_checked_before_reading(tmp_path, nep_command):
    (tmp_path / 'nep.in').write_text('type 11 H He Li Be B C N O F Ne Na\nzbl 2\n')
    (tmp_path / 'zbl.in').touch()
    result = subprocess.run(
        [nep_command], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert 'zbl.in supports at most 10 elements' in result.stderr
