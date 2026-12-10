"""The measurement script reports why an engine build failed."""

import pytest

import stage_timing


def test_a_build_that_exits_without_json_reports_its_exit_status_and_stderr(tmp_path):
    engine = tmp_path / "company_context" / "private_slack_graph.py"
    engine.parent.mkdir()
    engine.write_text("import sys\nprint('engine stopped: no settings', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match=r"(?s)exit status 3.*engine stopped: no settings"):
        stage_timing.build(tmp_path, tmp_path / "settings", tmp_path / "generation-1", {}, 1)
