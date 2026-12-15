import pytest

import stage_timing


def test_a_build_that_exits_without_json_reports_its_exit_status_and_stderr(tmp_path):
    engine = tmp_path / "company_context" / "private_slack_graph.py"
    engine.parent.mkdir()
    engine.write_text("import sys\nprint('engine stopped: no settings', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match=r"(?s)exit status 3.*engine stopped: no settings"):
        stage_timing.build(tmp_path, tmp_path / "settings", tmp_path / "generation-1", {}, 1)


@pytest.mark.parametrize("arguments", [["--records", "0"], ["--records", str(stage_timing.BATCH_SIZE + 1)], ["--previous", "0"],
                                       ["--withdraw", "-1"], ["--withdraw", "100"]])
def test_a_batch_the_engine_would_not_build_whole_or_on_an_empty_generation_is_refused(arguments, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["stage_timing.py", "--engine", "new=.", *arguments])
    monkeypatch.setattr(stage_timing, "measure", lambda *_: pytest.fail("the batch was measured"))
    with pytest.raises(SystemExit) as stopped:
        stage_timing.main()
    assert stopped.value.code == 2 and arguments[0] in capsys.readouterr().err


@pytest.mark.parametrize("remaining, indexed", [(1, ["slack:1", "slack:2", "slack:3"]), (0, ["slack:1", "slack:2"])])
def test_incomplete_measured_batch_is_refused(tmp_path, monkeypatch, remaining, indexed):
    from argparse import Namespace

    args = Namespace(previous=1, records=2, withdraw=0, dimensions=4, parallelism=1,
                     chat_latency=0, summary_latency=0, embedding_latency=0)
    replies = iter([{"remaining": 0}, {"remaining": remaining, "indexed": indexed, "stages": {}}])
    monkeypatch.setattr(stage_timing, "build", lambda *_: (next(replies), 1))
    monkeypatch.setattr(stage_timing, "call", lambda *_: {})
    with pytest.raises(RuntimeError, match="old cold.*incomplete"):
        stage_timing.measure_with("old", tmp_path, 1234, tmp_path, args)
