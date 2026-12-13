from summarizer.training.quality import quality_flags


def test_flags_repetition_and_numbers_not_in_source():
    flags = quality_flags("A study had 40 participants.", "There were 50 people. There were 50 people.")
    assert flags["numbers_absent_from_source"] == ["50"]
    assert flags["repeated_trigram_occurrences"] > 0
    assert flags["duplicate_sentences"] == 1
    assert not flags["empty_summary"]


def test_flags_empty_and_supported_number():
    assert quality_flags("The vote was 63 to 57.", "The winner got 63 votes.")["numbers_absent_from_source"] == []
    assert quality_flags("Article", " ")["empty_summary"]


def test_quality_flags_without_nli_has_no_nli_key():
    assert "nli" not in quality_flags("The vote was 63 to 57.", "The winner got 63 votes.")


def test_quality_flags_attaches_nli_result():
    class StubNLIScorer:
        def score(self, article, summary):
            assert article == "Maya received 63 votes."
            assert summary == "Maya got 57 votes."
            return {"entailment_ratio": 0.0, "total_sentences": 1, "entailed": 0, "contradictions": ["Maya got 57 votes."], "unsupported": []}

    flags = quality_flags("Maya received 63 votes.", "Maya got 57 votes.", nli_scorer=StubNLIScorer())
    assert flags["nli"]["contradictions"] == ["Maya got 57 votes."]
