import pytest

from bench.claude_pilot import fixture, score, template


def test_pilot_scoring_includes_failures_and_losses():
    scored = score(fixture())
    assert scored["synthetic"] and scored["decision"] == "fixture only"
    both = scored["overall"]
    assert both["regressions"] == [["click-repair", "repair-1"]]
    assert both["repeat"]["accepted"] == 23 and both["shared"]["accepted"] == 24
    assert both["repeat"]["usd_per_accepted"] == pytest.approx((.13 * 4 + .095 * 12) / 23)
    assert both["usd_per_accepted_savings_pct"] < 0 and len(both["more_expensive"]) == 4
    assert len(both["exploratory_paired_95_pct"]) == 2
    assert scored["families"]["docs"]["exploratory_paired_95_pct"] is None
    assert scored["families"]["docs"]["usd_per_accepted_savings_pct"] == pytest.approx(-30)
    assert set(template("fresh", "rtk")["versions"]) == {"fresh", "rtk"}
    with pytest.raises(ValueError):
        score(template())


@pytest.mark.parametrize("key,value", [("permissions", "different"), ("model", "other"), ("effort", "low"),
                                      ("cache", "warm"), ("checks", {}), ("usd", None), ("calls", -1)])
def test_pilot_refuses_unmatched_or_incomplete_arms(key, value):
    data = fixture()
    data["blocks"][0]["repeat"][key] = value
    with pytest.raises(ValueError):
        score(data)


def test_walkthrough_matches_the_archived_session_aggregates():
    from examples.claude_replay import panels
    text = "\n".join(line for title, lines in panels() for line in lines)
    assert "12 / 12 passed" in text and "49.7%" in text and "17.9 points" in text
    assert "Already working in one chat?" in text
