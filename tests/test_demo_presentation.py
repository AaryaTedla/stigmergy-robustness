"""Presentation regression checks for honest evidence and portable replay.

These tests exercise the presentation adapter without retraining or requiring
private checkpoints. Archived replay frames are checked for accounting and
local-data boundaries. Real checkpoint parity is an additional integration
check recorded in output/demo/verification.json, not assumed by these tests.
"""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('presentation_demo',ROOT/'output/demo/demo.py')
demo=importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def test_selection_uses_median_and_numeric_seed_tie_break():
    """A large outlier must not become the illustrative example by default."""
    rows=[dict(profile='sustained_3',injection_loss_units=str(loss),training_seed=str(seed),map_seed='100',action_seed='7')
          for loss,seed in [(0,7),(-5,17),(5,27),(13,17),(13,7),(90,27)]]
    chosen,median=demo.select_case(rows)
    assert median==13 and chosen['training_seed']=='7'


def test_replay_counts_and_no_injection_control_agree():
    """Clean/disabled parity and all-frame food accounting are preserved."""
    meta,data=demo.load_data()
    assert data['clean']==data['injection_disabled']
    for frames in data.values():
        for step,frame in enumerate(frames):
            assert frame['step']==step
            assert frame['team']+sum(map(sum,frame['food']))+sum(frame['carrying'])==100
            assert 0<=frame['honest']<=frame['team']
    assert data['injection_disabled'][-1]['honest']-data['attacked'][-1]['honest']==13
    assert meta['aggregate_mean']==pytest.approx(10.5277777778)
    assert meta['aggregate_harmed']==18 and meta['aggregate_groups']==36


def test_csv_has_only_local_inputs_and_pre_action_history():
    """The teaching extract contains 70 inputs and no attack metadata/outcomes."""
    import csv
    rows=list(csv.DictReader((demo.HERE/'local_inputs_sample.csv').open()))
    assert len(rows)==4 and all(len(r)==70 for r in rows)
    assert all(k.startswith(('observation_before_','history_')) for k in rows[0])
    example=json.loads((demo.HERE/'record_example.json').read_text())
    assert example['step']==200 and len(example['observation_before'])==58
    assert len(example['history'])==12


def test_renderer_outputs_full_hd_and_rejects_offscreen_text():
    """All tested demo scenes use the same 1080p renderer and readable text."""
    pytest.importorskip('PIL')
    meta,data=demo.load_data();r=demo.Renderer(meta)
    original=r.text
    def checked(xy,text,size=32,fill='#18333d',bold=False):
        font=(r.bold if bold else r.fonts)[size]
        assert xy[0]+font.getlength(text)<=1900, text
        return original(xy,text,size,fill,bold)
    r.text=checked
    assert r.scene('clean',data['clean'][0]).size==(1920,1080)
    assert r.scene('compare',data['injection_disabled'][-1],data['attacked'][-1]).size==(1920,1080)
