"""Set definitions in scripts/eval_bandgap/multiprop_eval_sets.sh, checked with DRY_RUN=1
(prints each set's run_eval_resumable.sh call instead of running it)."""

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_bandgap" / "multiprop_eval_sets.sh"


def dry(sets, ngpu=1):
    # REPO and SET_PREFIX make the call harmless even if DRY_RUN were ignored: a missing
    # run_eval_resumable.sh, and set dirs/logs that never collide with real results.
    env = dict(os.environ, DRY_RUN="1", SETS=sets, NGPU=str(ngpu), ZATOM_CKPT="x.ckpt",
               REPO="/nonexistent-zatom-repo", SET_PREFIX="dryrun_")
    proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env)
    return proc


def calls(proc):
    out = {}
    for line in proc.stdout.splitlines():
        if "DRY " in line:
            call = line.split("DRY ")[1].removeprefix("dryrun_")
            out[call.split()[0]] = call
    return out


def test_original_sets_unchanged():
    c = calls(dry("mp_bg_cfg5 mp_ehull_cfg2 mp_combo_pp"))
    assert c["mp_bg_cfg5"].startswith("mp_bg_cfg5 5 200 0.5 1.0 2.0 3.0 4.0 |")
    assert c["mp_ehull_cfg2"].startswith("mp_ehull_cfg2 2 1000 nan |")
    assert "--guidance band_gap=5 --guidance e_above_hull=2 --guidance required_elements=2" in c["mp_combo_pp"]


def test_scale_sweep_names_parse_guidance_from_suffix():
    proc = dry("mp_bg_cfg7 mp_ehull_cfg4 mp_eform_cfg1 mp_chemsys_cfg4")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    c = calls(proc)
    assert c["mp_bg_cfg7"].startswith("mp_bg_cfg7 7 200 0.5 1.0 2.0 3.0 4.0 |")
    assert c["mp_ehull_cfg4"].startswith("mp_ehull_cfg4 4 500 nan |")
    assert "--cond e_above_hull=0" in c["mp_ehull_cfg4"]
    assert c["mp_eform_cfg1"].startswith("mp_eform_cfg1 1 500 nan |")
    assert "--cond formation_energy_per_atom=-2.0" in c["mp_eform_cfg1"]
    assert c["mp_chemsys_cfg4"].startswith("mp_chemsys_cfg4 4 500 nan |")


def test_high_guidance_combo():
    c = calls(dry("mp_combo_pp_hi"))
    s = c["mp_combo_pp_hi"]
    assert s.startswith("mp_combo_pp_hi 1 250 1.0 3.0 |")
    assert "--guidance band_gap=7 --guidance e_above_hull=4 --guidance required_elements=4" in s
    assert "--cond e_above_hull=0 --cond required_elements=O" in s


def test_unknown_set_fails():
    proc = dry("mp_nonsense")
    assert proc.returncode != 0
    assert "unknown set mp_nonsense" in proc.stdout


def test_unconditional_set_has_no_conditions():
    c = calls(dry("mp_uncond"))
    s = c["mp_uncond"]
    assert s.startswith("mp_uncond 0 1000 nan |")
    assert "--cond" not in s and "--guidance" not in s


def test_untested_scales_parse():
    c = calls(dry("mp_bg_cfg4 mp_ehull_cfg3"))
    assert c["mp_bg_cfg4"].startswith("mp_bg_cfg4 4 200 ")
    assert c["mp_ehull_cfg3"].startswith("mp_ehull_cfg3 3 500 nan |")


def test_grpo_eval_launcher_dry_run_uses_prefix_and_checkpoint(tmp_path):
    launcher = SCRIPT.parents[2] / "scripts" / "perlmutter" / "regular" / "eval_grpo.sh"
    ck = tmp_path / "grpo.ckpt"
    ck.write_text("x")
    env = dict(os.environ, DRY_RUN="1", NGPU="1", REPO="/nonexistent-zatom-repo", SLURM_SUBMIT_DIR=str(SCRIPT.parents[2]))
    proc = subprocess.run(["bash", str(launcher), str(ck), "dryrun_grpo_", str(tmp_path / "base.ckpt")],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [l.split("DRY ")[1] for l in proc.stdout.splitlines() if "DRY " in l]
    names = [l.split()[0] for l in lines]
    for s in ["mp_bg_cfg5", "mp_ehull_cfg2", "mp_chemsys_cfg2", "mp_eform_cfg2", "mp_combo_pp", "mp_uncond"]:
        assert "dryrun_grpo_" + s in names
    assert "mp_uncond" in names  # base model's unconditional reference, unprefixed
    assert f"ckpt={ck}" in proc.stdout and f"ckpt={tmp_path / 'base.ckpt'}" in proc.stdout
