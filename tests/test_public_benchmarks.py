"""Smoke test for the public-benchmark adapter on a tiny LongMemEval-shaped file."""

import json
from pathlib import Path

from evaluation.public_benchmarks import load_cases, load_longmemeval, main

LME_ITEM = {
    "question_id": "q1",
    "question_type": "knowledge-update",
    "question": "Which frontend framework does our app use now?",
    "answer": "Angular",
    "question_date": "2023/04/10 (Mon) 10:00",
    "haystack_dates": ["2023/01/05 (Thu) 09:00", "2023/03/02 (Thu) 09:00"],
    "haystack_session_ids": ["s1", "s2"],
    "haystack_sessions": [
        [{"role": "user", "content": "Our app uses React."}, {"role": "assistant", "content": "ok"}],
        [{"role": "user", "content": "We moved to Angular."}],
    ],
    "answer_session_ids": ["s2"],
}


def test_longmemeval_conversion_and_run(tmp_path: Path) -> None:
    src = tmp_path / "lme.json"
    src.write_text(json.dumps([LME_ITEM, {**LME_ITEM, "question_id": "q2", "question_type": "multi-session"}]))
    cases = load_longmemeval(src, ("knowledge-update",))
    assert [c.id for c in cases] == ["q1"]
    assert [t["text"] for t in cases[0].turns] == ["Our app uses React.", "We moved to Angular."]

    out = tmp_path / "out"
    main(["--format", "longmemeval", "--input", str(src), "--output", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary) == {"Conventional Baseline", "TP-MLE"}
    assert summary["TP-MLE"]["answer_hit_rate"] == 1.0


def test_common_case_format_scores_stale(tmp_path: Path) -> None:
    case = {
        "id": "c1", "query": "Help me write a frontend component.",
        "query_date": "2023-04-10",
        "turns": [
            {"text": "Our app uses React.", "date": "2023-01-05"},
            {"text": "We moved to Angular.", "date": "2023-03-02"},
        ],
        "answer": "Angular", "stale_answers": ["React"],
    }
    src = tmp_path / "cases.jsonl"
    src.write_text(json.dumps(case) + "\n")
    assert load_cases(src)[0].stale_answers == ["React"]
    out = tmp_path / "out"
    main(["--format", "cases", "--input", str(src), "--output", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["TP-MLE"]["stale_error_rate"] == 0.0
