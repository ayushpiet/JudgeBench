import pytest
from app.services.verdict_parser import parse_verdict, VerdictParsingError

def test_parse_valid_json():
    raw = """{
      "criteria": [
        {"name": "Accuracy", "score_a": 8.0, "score_b": 7.0, "reason": "A was better"}
      ],
      "overall_score_a": 8.0,
      "overall_score_b": 7.0,
      "winner": "A",
      "confidence": 0.9,
      "rationale": "Overall A answered the prompt."
    }"""
    verdict = parse_verdict(raw)
    assert verdict.winner == "A"
    assert verdict.confidence == 0.9
    assert len(verdict.criteria) == 1
    assert verdict.criteria[0].name == "Accuracy"

def test_parse_fenced_json():
    raw = """Some text before the block.
```json
{
  "criteria": [],
  "overall_score_a": 5.0,
  "overall_score_b": 5.0,
  "winner": "TIE",
  "confidence": 0.5,
  "rationale": "Same"
}
```
Some text after the block."""
    verdict = parse_verdict(raw)
    assert verdict.winner == "TIE"
    assert verdict.overall_score_a == 5.0

def test_parse_embedded_json():
    raw = """Here is the structured evaluation result:
{
  "criteria": [
    {"name": "Style", "score_a": 6.5, "score_b": 7.0, "reason": "B is smoother"}
  ],
  "overall_score_a": 6.5,
  "overall_score_b": 7.0,
  "winner": "B",
  "confidence": 0.8,
  "rationale": "B is slightly more natural in flow."
}
Hope this helps!"""
    verdict = parse_verdict(raw)
    assert verdict.winner == "B"
    assert verdict.criteria[0].name == "Style"

def test_parse_invalid_json():
    # Malformed curly braces
    raw = "{invalid json: text}"
    with pytest.raises(VerdictParsingError, match="Malformed JSON"):
        parse_verdict(raw)

    # Empty raw text
    with pytest.raises(VerdictParsingError, match="Empty or blank raw text"):
        parse_verdict("")

    # No JSON block at all
    with pytest.raises(VerdictParsingError, match="Failed to locate JSON payload"):
        parse_verdict("This has no curly braces at all.")

def test_parse_invalid_schema():
    # Missing required field 'rationale'
    raw = """{
      "criteria": [],
      "overall_score_a": 5.0,
      "overall_score_b": 5.0,
      "winner": "TIE",
      "confidence": 0.5
    }"""
    with pytest.raises(VerdictParsingError, match="Validation failed|Field 'rationale'"):
        parse_verdict(raw)

def test_parse_invalid_score():
    # Score A > 10.0
    raw = """{
      "criteria": [],
      "overall_score_a": 10.5,
      "overall_score_b": 5.0,
      "winner": "TIE",
      "confidence": 0.5,
      "rationale": "Reason"
    }"""
    with pytest.raises(VerdictParsingError, match="Validation failed|Field 'overall_score_a'"):
        parse_verdict(raw)

def test_parse_invalid_winner():
    # Winner is invalid string
    raw = """{
      "criteria": [],
      "overall_score_a": 5.0,
      "overall_score_b": 5.0,
      "winner": "C",
      "confidence": 0.5,
      "rationale": "Reason"
    }"""
    with pytest.raises(VerdictParsingError, match="Validation failed|Field 'winner'"):
        parse_verdict(raw)

def test_parse_invalid_confidence():
    # Confidence > 1.0
    raw = """{
      "criteria": [],
      "overall_score_a": 5.0,
      "overall_score_b": 5.0,
      "winner": "TIE",
      "confidence": 1.2,
      "rationale": "Reason"
    }"""
    with pytest.raises(VerdictParsingError, match="Validation failed|Field 'confidence'"):
        parse_verdict(raw)
