import json

import pytest

from experiments.mgpu.bench import matrix
from experiments.mgpu.handoff import launch, output_name, parse_args
from experiments.mgpu.tests.test_handoff import FakeTrainer, config_for


@pytest.mark.parametrize("flags,prefix", [
    (["--L", "7", "--sequential"], "seq_N7_w1"),
    (["--L", "3", "--workers", "2", "--devices", "0,0"], "ho_N7L3_w2"),
])
def test_compile_flag_and_filename(flags, prefix):
    args = ["--seq", "tiny", "--N", "7", "--frames", "4", "--tag", "_test", *flags]
    eager = parse_args(args)
    compiled = parse_args([*args, "--compile"])
    assert vars(compiled) == {**vars(eager), "compile": True}
    assert eager.compile is False
    assert output_name(compiled) == f"{prefix}_c_4_test"
    assert output_name(eager) == f"{prefix}_4_test"


@pytest.mark.parametrize("name", ["full", "h100", "smoke"])
def test_handoff_matrix_compile_modes(name):
    entries = {entry["id"]: entry for entry in matrix.plan(name, 8)
               if entry["cmd"][1] == "mgpu/handoff.py"}
    for job_id, entry in entries.items():
        config = parse_args(entry["cmd"][2:])
        assert config.compile is (name != "smoke" and job_id != "C-w4-L125-eager")
        assert entry["out"] == f"{config.seq}/{output_name(config)}.json"
    if name == "full":
        eager = parse_args(entries["C-w4-L125-eager"]["cmd"][2:])
        compiled = parse_args(entries["C-w4-L125"]["cmd"][2:])
        assert vars(eager) == {**vars(compiled), "compile": False, "tag": "_C-w4-L125-eager"}


def test_default_eager_output(tmp_path):
    config = config_for(tmp_path, frames=3)
    path = launch(config, FakeTrainer)
    assert path.name == "ho_N7L3_w2_3.json"
    assert path.with_suffix(".events.jsonl").is_file()
    result = json.loads(path.read_text())
    assert result["sched"] == "wfcN7L3"
    assert result["complete"] is True
    assert result["frames_done"] == 3
    assert result["config"]["compile"] is False
    assert "compile_eager_terms" not in result["config"]
    assert result["timing"]["compile_s"] == 0
    assert [row["frame"] for row in result["per_frame"]] == [0, 1, 2]
    assert result["per_frame"][2]["sources"] == {"init": [1, 3], "ref": [1, 3], "prev": [0, 7]}
