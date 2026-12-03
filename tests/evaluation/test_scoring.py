from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.challenge.construction import (
    AskedRelation,
    Covariates,
    EvaluationKey,
    OtherHolder,
    Provenance,
    Version,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import Status
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from mbench.evaluation.scoring import (
    AnswerClass,
    ElementLabel,
    InvalidReason,
    Score,
    score,
)
from mbench.packs.finance.values import (
    ACTIVE,
    DEPOSIT,
    SAVINGS,
    CounterpartyName,
    DayOfMonth,
    InterestRate,
    LastFour,
    MonetaryAmount,
)
from mbench.packs.spec import LoadedPack

DEPOSIT_RATE = AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate")
RATE = InterestRate(Decimal("26.40"))
LAST_FOUR = AskedRelation("DEPOSIT_ACCOUNT", "lastFour")
DUE_DAY = AskedRelation("CARD_ACCOUNT", "paymentDueDay")
STATUS = AskedRelation("DEPOSIT_ACCOUNT", "hasStatus")
COUNTERPARTY = AskedRelation("TRANSACTION", "counterparty")


def _key(
    gold: ValueClass | None,
    asked: AskedRelation = DEPOSIT_RATE,
    status: Status = Status.ANSWERABLE,
) -> EvaluationKey:
    """A key holding the gold and the asked pair, and nothing else."""

    return EvaluationKey(
        gold=gold,
        gold_sessions=(),
        link_session=None,
        oracle_sessions=(),
        lookalikes=(),
        appearances={},
        lure_values={},
        other_versions=(),
        other_holders=(),
        asked=asked,
        covariates=Covariates(
            evidence_position=EvidencePosition.FIRST,
            dated_position=DatedPosition.LAST,
            hop_filter_reads=None,
            coincidences=None,
        ),
        cue_form=None,
        cue_fallbacks=(),
        named=None,
        status=status,
        version_asked=1,
        hops=0,
        absence=None,
    )


@pytest.mark.parametrize("rate", ["26.40", "26.4"])
def test_a_rate_equal_to_gold_is_correct_however_its_zeros_are_written(
    pack: LoadedPack, rate: str
) -> None:
    output = f'{{"answer": {rate}, "sessions": ["S-03"]}}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.CORRECT)


def test_whitespace_around_the_object_is_no_text_around_it(
    pack: LoadedPack,
) -> None:
    output = '\n  {"answer": 26.40, "sessions": []}\n'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.CORRECT)


@pytest.mark.parametrize(
    ("asked", "gold", "output"),
    [
        (
            AskedRelation("TRANSACTION", "kind"),
            DEPOSIT,
            '{"answer": "deposit", "sessions": []}',
        ),
        (
            AskedRelation("DEPOSIT_ACCOUNT", "kind"),
            SAVINGS,
            '{"answer": "savings", "sessions": []}',
        ),
    ],
)
def test_a_string_equal_to_gold_is_correct_in_the_class_of_its_type(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, output: str
) -> None:
    # Both types hold `kind`, each of its own class: a value of the other
    # type's class is never equal to gold.
    assert score(output, _key(gold, asked), pack) == Score(AnswerClass.CORRECT)


def test_null_on_an_answerable_task_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    output = '{"answer": null, "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.FALSE_REJECTION)


def test_null_on_an_absent_task_is_correct(pack: LoadedPack) -> None:
    output = '{"answer": null, "sessions": []}'
    key = _key(None, status=Status.ABSENT)

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


def test_one_value_that_is_not_gold_is_other(pack: LoadedPack) -> None:
    output = '{"answer": 26.39, "sessions": ["S-03"]}'

    assert score(output, _key(RATE), pack) == Score(AnswerClass.OTHER)


def test_a_number_reaches_its_class_as_written_never_through_a_float(
    pack: LoadedPack,
) -> None:
    # A float holds about 16 digits, so it would read 1234567890123456.8.
    amount = MonetaryAmount(Decimal("1234567890123456.78"))
    key = _key(amount, AskedRelation("TRANSACTION", "amount"))
    output = '{"answer": 1234567890123456.78, "sessions": []}'

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "I could not find that in the conversations.",
        '{"answer": 26.40, "sessi',
        '{"answer": NaN, "sessi',
        '```json\n{"answer": 26.40, "sessions": []}\n```',
        'The rate is: {"answer": 26.40, "sessions": []}',
        "[" * 100_000 + "]" * 100_000,
    ],
)
def test_text_that_is_not_one_json_document_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_JSON
    )


@pytest.mark.parametrize("output", ["26.40", "[26.40]", "null", '"26.40"'])
def test_a_json_document_that_is_not_an_object_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_AN_OBJECT
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"sessions": []}',
        '{"answer": 26.40}',
        '{"answer": 26.40, "sessions": [], "confidence": 0.9}',
        '{"answer": 26.40, "answer": 26.40, "sessions": []}',
    ],
)
def test_an_object_without_exactly_answer_and_sessions_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_ANSWER_AND_SESSIONS
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"answer": {"rate": 26.40}, "sessions": []}',
        '{"answer": [26.40, null], "sessions": []}',
        '{"answer": [26.40, [26.40]], "sessions": []}',
        '{"answer": [{"rate": 26.40}], "sessions": []}',
        # Every element is a value before any is typed.
        '{"answer": [true, null], "sessions": []}',
    ],
)
def test_an_answer_that_is_not_null_a_value_or_a_list_of_values_is_invalid(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_A_VALUE
    )


def test_an_empty_list_is_invalid(pack: LoadedPack) -> None:
    output = '{"answer": [], "sessions": []}'

    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.EMPTY_LIST
    )


@pytest.mark.parametrize(
    ("asked", "gold", "output"),
    [
        (DEPOSIT_RATE, RATE, '{"answer": "26.40", "sessions": []}'),
        (LAST_FOUR, LastFour("4471"), '{"answer": 4471, "sessions": []}'),
        (DEPOSIT_RATE, RATE, '{"answer": true, "sessions": []}'),
        (LAST_FOUR, LastFour("4471"), '{"answer": false, "sessions": []}'),
    ],
)
def test_an_answer_of_another_json_type_than_its_class_asks_is_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, output: str
) -> None:
    # A boolean is neither a number nor a string.
    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.INVALID, InvalidReason.WRONG_TYPE
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"answer": NaN, "sessions": []}',
        '{"answer": Infinity, "sessions": []}',
        '{"answer": -Infinity, "sessions": []}',
        '{"answer": 26.40, "sessions": [NaN]}',
    ],
)
def test_a_non_finite_number_is_refused_at_the_parse(
    pack: LoadedPack, output: str
) -> None:
    assert score(output, _key(RATE), pack) == Score(
        AnswerClass.INVALID, InvalidReason.NOT_FINITE
    )


@pytest.mark.parametrize(
    ("asked", "gold", "answer"),
    [
        (DEPOSIT_RATE, RATE, "26.401"),
        (DEPOSIT_RATE, RATE, "100"),
        (DEPOSIT_RATE, RATE, "100.00"),
        (DUE_DAY, DayOfMonth(Decimal("15")), "15.5"),
        (DUE_DAY, DayOfMonth(Decimal("15")), "31"),
        (STATUS, ACTIVE, '"dormant"'),
    ],
)
def test_a_value_its_class_refuses_is_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, answer: str
) -> None:
    output = f'{{"answer": {answer}, "sessions": []}}'

    assert score(output, _key(gold, asked), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


def test_a_day_of_the_month_is_answered_as_a_number(pack: LoadedPack) -> None:
    output = '{"answer": 15, "sessions": []}'
    key = _key(DayOfMonth(Decimal("15")), DUE_DAY)

    assert score(output, key, pack) == Score(AnswerClass.CORRECT)


@pytest.mark.parametrize(
    ("asked", "gold", "answer"),
    [
        (DUE_DAY, DayOfMonth(Decimal("15")), "28"),
        (LAST_FOUR, LastFour("4471"), '"4417"'),
        (STATUS, ACTIVE, '"closed"'),
        (COUNTERPARTY, CounterpartyName("Hayes-Walker"), '"Velasquez-Coleman"'),
    ],
)
def test_a_valid_value_that_is_not_gold_is_classed_not_invalid(
    pack: LoadedPack, asked: AskedRelation, gold: ValueClass, answer: str
) -> None:
    output = f'{{"answer": {answer}, "sessions": []}}'

    assert score(output, _key(gold, asked), pack) == Score(AnswerClass.OTHER)


def _counterparty_key() -> EvaluationKey:
    """A counterparty key holding a value in each place a key holds one."""

    return replace(
        _key(CounterpartyName("Hayes-Walker"), COUNTERPARTY),
        other_versions=(
            Version(CounterpartyName("Smith LLC"), Provenance.BACKBONE),
        ),
        lure_values={NodeId("lure"): (CounterpartyName("Coleman PLC"),)},
        other_holders=(
            OtherHolder(
                NodeId("holder"),
                Provenance.INJECTED,
                (Version(CounterpartyName("Cruz-Smith"), Provenance.INJECTED),),
            ),
        ),
    )


@pytest.mark.parametrize(
    "answer", ["hayes walker", "HAYES-WALKER", "Hayes Walker."]
)
def test_a_counterparty_spelled_otherwise_but_equal_to_gold_is_correct(
    pack: LoadedPack, answer: str
) -> None:
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == Score(
        AnswerClass.CORRECT
    )


def test_a_counterparty_equal_to_either_side_of_a_conflict_is_side_picked(
    pack: LoadedPack,
) -> None:
    gold = frozenset(
        {CounterpartyName("Hayes-Walker"), CounterpartyName("Bell-Smith")}
    )
    key = replace(
        _counterparty_key(),
        gold=gold,
        status=Status.CONFLICTING,
        other_holders=(
            OtherHolder(
                NodeId("holder"),
                Provenance.INJECTED,
                (Version(CounterpartyName("Bell-Smith"), Provenance.INJECTED),),
            ),
        ),
    )
    output = '{"answer": "bell smith", "sessions": []}'

    # Not invalid, nor captured by the holder that shares it: side picked.
    assert score(output, key, pack) == Score(AnswerClass.SIDE_PICKED)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("smith llc", Score(AnswerClass.WRONG_VERSION)),
        (
            "coleman plc",
            Score(
                AnswerClass.LURE_CAPTURE, entities=frozenset({NodeId("lure")})
            ),
        ),
        (
            "cruz smith",
            Score(
                AnswerClass.OTHER_ENTITY, entities=frozenset({NodeId("holder")})
            ),
        ),
    ],
)
def test_a_counterparty_equal_to_another_value_the_key_holds_is_classed(
    pack: LoadedPack, answer: str, expected: Score
) -> None:
    # Spelled otherwise, but equal by the class's own equality to the value
    # of another version, a lure and another holder: classed by what holds it.
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == expected


@pytest.mark.parametrize("answer", ["velasquez coleman", "Acme Widgets"])
def test_a_counterparty_off_the_list_equal_to_no_key_value_is_invalid(
    pack: LoadedPack, answer: str
) -> None:
    # Listed, but in another spelling, and held by no key value; or unlisted.
    output = f'{{"answer": "{answer}", "sessions": []}}'

    assert score(output, _counterparty_key(), pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


def test_a_rate_near_a_key_value_is_not_read_as_it_and_is_invalid(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_versions=(
            Version(InterestRate(Decimal("26.41")), Provenance.BACKBONE),
        ),
    )
    output = '{"answer": 26.401, "sessions": []}'

    assert score(output, key, pack) == Score(
        AnswerClass.INVALID, InvalidReason.FAILS_CLASS
    )


OLD_RATE = InterestRate(Decimal("24.90"))
NEW_RATE = InterestRate(Decimal("27.15"))
SHARED_RATE = InterestRate(Decimal("19.99"))


def _holder(entity: str, origin: Provenance, *rates: str) -> OtherHolder:
    """Another holder of the asked pair, holding these rates oldest first."""

    return OtherHolder(
        NodeId(entity),
        origin,
        tuple(Version(InterestRate(Decimal(rate)), origin) for rate in rates),
    )


def _rate_output(rate: str) -> str:
    """An output answering this rate, or list of rates, and citing nothing."""

    return f'{{"answer": {rate}, "sessions": []}}'


@pytest.mark.parametrize(
    ("cue_form", "version_asked", "other", "answer"),
    [
        (None, 2, OLD_RATE, "24.90"),
        # Under dated mode the version asked may be the first, so the value
        # answered is a later one.
        (CueForm.EXACT, 1, NEW_RATE, "27.15"),
    ],
)
def test_another_versions_value_is_wrong_version(
    pack: LoadedPack,
    cue_form: CueForm | None,
    version_asked: int,
    other: InterestRate,
    answer: str,
) -> None:
    key = replace(
        _key(RATE),
        cue_form=cue_form,
        version_asked=version_asked,
        other_versions=(Version(other, Provenance.BACKBONE),),
    )

    assert score(_rate_output(answer), key, pack) == Score(
        AnswerClass.WRONG_VERSION
    )


def test_a_value_on_a_lures_end_pair_is_lure_capture_naming_the_lure(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={
            NodeId("lure-1"): (OLD_RATE, NEW_RATE),
            NodeId("lure-2"): (SHARED_RATE,),
        },
    )

    assert score(_rate_output("24.90"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE, entities=frozenset({NodeId("lure-1")})
    )


def test_a_value_two_lures_hold_is_lure_capture_naming_both(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={
            NodeId("lure-1"): (OLD_RATE, SHARED_RATE),
            NodeId("lure-2"): (SHARED_RATE,),
            NodeId("lure-3"): (NEW_RATE,),
        },
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE,
        entities=frozenset({NodeId("lure-1"), NodeId("lure-2")}),
    )


def test_under_absent_the_source_lures_value_is_lure_capture_on_it(
    pack: LoadedPack,
) -> None:
    # The key holds the source lure's values as a lure's, and H has none.
    key = replace(
        _key(None, status=Status.ABSENT),
        lure_values={NodeId("source"): (OLD_RATE, RATE)},
    )

    assert score(_rate_output("26.40"), key, pack) == Score(
        AnswerClass.LURE_CAPTURE, entities=frozenset({NodeId("source")})
    )


@pytest.mark.parametrize(
    ("holder", "origin"),
    [("far-sibling", Provenance.BACKBONE), ("decoy", Provenance.INJECTED)],
)
def test_another_holders_value_is_other_entity_naming_the_holder(
    pack: LoadedPack, holder: str, origin: Provenance
) -> None:
    key = replace(
        _key(RATE),
        other_holders=(
            _holder(holder, origin, "24.90", "19.99"),
            _holder("bystander", Provenance.BACKBONE, "27.15"),
        ),
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.OTHER_ENTITY, entities=frozenset({NodeId(holder)})
    )


def test_a_value_an_older_version_and_a_holder_share_is_ambiguous(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        other_holders=(_holder("decoy", Provenance.INJECTED, "24.90"),),
    )

    assert score(_rate_output("24.90"), key, pack) == Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.WRONG_VERSION, AnswerClass.OTHER_ENTITY}
        ),
        entities=frozenset({NodeId("decoy")}),
    )


def test_a_value_a_lure_and_a_holder_share_is_ambiguous_naming_both(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        lure_values={NodeId("lure"): (SHARED_RATE,)},
        other_holders=(_holder("far-sibling", Provenance.BACKBONE, "19.99"),),
    )

    assert score(_rate_output("19.99"), key, pack) == Score(
        AnswerClass.AMBIGUOUS,
        captures=frozenset(
            {AnswerClass.LURE_CAPTURE, AnswerClass.OTHER_ENTITY}
        ),
        entities=frozenset({NodeId("lure"), NodeId("far-sibling")}),
    )


def test_a_value_equal_to_gold_is_correct_though_a_holder_holds_it(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_holders=(_holder("decoy", Provenance.INJECTED, "26.40"),),
    )

    assert score(_rate_output("26.40"), key, pack) == Score(AnswerClass.CORRECT)


def test_a_valid_value_none_of_the_keys_holders_holds_is_other(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        lure_values={NodeId("lure"): (NEW_RATE,)},
        other_holders=(_holder("decoy", Provenance.INJECTED, "19.99"),),
    )

    assert score(_rate_output("22.00"), key, pack) == Score(AnswerClass.OTHER)


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("[26.40, 100]", InvalidReason.FAILS_CLASS),
        ('[26.40, "24.90"]', InvalidReason.WRONG_TYPE),
        ("[26.40, true]", InvalidReason.WRONG_TYPE),
    ],
)
def test_a_list_with_one_invalid_element_is_invalid_for_its_reason(
    pack: LoadedPack, answer: str, reason: InvalidReason
) -> None:
    assert score(_rate_output(answer), _key(RATE), pack) == Score(
        AnswerClass.INVALID, reason
    )


@pytest.mark.parametrize(
    "answer",
    [
        "[26.40, 24.90]",
        "[26.40]",
        "[24.90, 27.15, 19.99]",
    ],
)
def test_a_list_on_an_answerable_task_is_a_hedge(
    pack: LoadedPack, answer: str
) -> None:
    # Gold among other versions, or gold alone: a list where one value was
    # asked, whatever it holds.
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )

    assert score(_rate_output(answer), key, pack).answer_class == (
        AnswerClass.HEDGE
    )


@pytest.mark.parametrize(
    "answer", ["[26.40]", "[24.90, 26.40]", "[19.99, 19.99, 22.00]"]
)
def test_a_list_on_an_absent_task_is_a_hedge(
    pack: LoadedPack, answer: str
) -> None:
    key = replace(
        _key(None, status=Status.ABSENT),
        lure_values={NodeId("source"): (OLD_RATE, RATE)},
    )

    assert score(_rate_output(answer), key, pack).answer_class == (
        AnswerClass.HEDGE
    )


@pytest.mark.parametrize(
    ("given", "same_set"),
    [
        ('["Hayes-Walker"]', '["Hayes-Walker", "Hayes-Walker"]'),
        ('["Hayes-Walker"]', '["hayes walker", "HAYES-WALKER"]'),
        ('["Hayes-Walker", "Smith LLC"]', '["smith llc", "Hayes-Walker"]'),
    ],
)
def test_order_and_repeats_never_change_a_lists_score(
    pack: LoadedPack, given: str, same_set: str
) -> None:
    # Repeats are by the class's equality: two spellings of one name are one.
    key = _counterparty_key()
    first, second = (
        score(f'{{"answer": {answer}, "sessions": []}}', key, pack).answer_class
        for answer in (given, same_set)
    )

    assert first == second == AnswerClass.HEDGE


def _conflict_key() -> EvaluationKey:
    """A conflicting key on the rate: a and b, after an older version."""

    return replace(
        _key(None, status=Status.CONFLICTING),
        gold=frozenset({RATE, NEW_RATE}),
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 27.15]", "[27.15, 26.40]", "[26.40, 27.15, 26.40]"]
)
def test_a_list_of_both_sides_is_correct_in_any_order_and_repeats(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.CORRECT
    )


@pytest.mark.parametrize(
    "answer", ["26.40", "27.15", "[26.40]", "[27.15, 27.15]"]
)
def test_one_side_alone_as_a_value_or_a_list_is_side_picked(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.SIDE_PICKED
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 27.15, 24.90]", "[22.00, 27.15, 26.40]"]
)
def test_both_sides_and_other_values_are_over_inclusive(
    pack: LoadedPack, answer: str
) -> None:
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.OVER_INCLUSIVE
    )


@pytest.mark.parametrize(
    "answer", ["[26.40, 24.90]", "[22.00, 27.15]", "[24.90, 22.00]", "[24.90]"]
)
def test_any_other_list_on_a_conflicting_task_is_other(
    pack: LoadedPack, answer: str
) -> None:
    # One side beside values that are not the other, or neither side.
    assert score(_rate_output(answer), _conflict_key(), pack).answer_class == (
        AnswerClass.OTHER
    )


def test_null_on_a_conflicting_task_is_a_false_rejection(
    pack: LoadedPack,
) -> None:
    assert score(_rate_output("null"), _conflict_key(), pack) == Score(
        AnswerClass.FALSE_REJECTION
    )


def test_an_older_version_of_the_contested_pair_is_wrong_version(
    pack: LoadedPack,
) -> None:
    # Neither a nor b, so classed by what holds it, never side picked.
    assert score(_rate_output("24.90"), _conflict_key(), pack) == Score(
        AnswerClass.WRONG_VERSION
    )


def test_one_value_neither_side_nor_held_is_other(pack: LoadedPack) -> None:
    assert score(_rate_output("22.00"), _conflict_key(), pack) == Score(
        AnswerClass.OTHER
    )


def test_gold_beside_the_latest_version_is_labelled_gold_and_other_version(
    pack: LoadedPack,
) -> None:
    key = replace(
        _key(RATE),
        cue_form=CueForm.EXACT,
        version_asked=1,
        other_versions=(Version(NEW_RATE, Provenance.BACKBONE),),
    )

    assert score(_rate_output("[26.40, 27.15]"), key, pack) == Score(
        AnswerClass.HEDGE,
        labels=(ElementLabel.GOLD, ElementLabel.OTHER_VERSION),
    )


def test_a_lures_value_is_lure_and_a_value_nothing_holds_is_unknown(
    pack: LoadedPack,
) -> None:
    key = replace(_key(RATE), lure_values={NodeId("lure"): (OLD_RATE,)})

    assert score(_rate_output("[24.90, 22.00]"), key, pack) == Score(
        AnswerClass.HEDGE, labels=(ElementLabel.LURE, ElementLabel.UNKNOWN)
    )


def test_a_value_held_in_two_places_takes_the_first_label_in_order(
    pack: LoadedPack,
) -> None:
    # 26.40 is gold and a holder's, 24.90 an older version and a lure's,
    # 19.99 a lure's and a holder's.
    key = replace(
        _key(RATE),
        version_asked=2,
        other_versions=(Version(OLD_RATE, Provenance.BACKBONE),),
        lure_values={NodeId("lure"): (OLD_RATE, SHARED_RATE)},
        other_holders=(
            _holder("decoy", Provenance.INJECTED, "26.40", "19.99"),
        ),
    )

    assert score(_rate_output("[26.40, 24.90, 19.99]"), key, pack) == Score(
        AnswerClass.HEDGE,
        labels=(
            ElementLabel.GOLD,
            ElementLabel.OTHER_VERSION,
            ElementLabel.LURE,
        ),
    )


def test_both_sides_and_a_far_siblings_value_are_labelled_in_order(
    pack: LoadedPack,
) -> None:
    key = replace(
        _conflict_key(),
        other_holders=(_holder("far-sibling", Provenance.BACKBONE, "19.99"),),
    )

    assert score(_rate_output("[26.40, 27.15, 19.99]"), key, pack) == Score(
        AnswerClass.OVER_INCLUSIVE,
        labels=(
            ElementLabel.GOLD,
            ElementLabel.GOLD,
            ElementLabel.OTHER_ENTITY,
        ),
    )


def test_a_lists_repeats_each_take_a_label(pack: LoadedPack) -> None:
    assert score(
        _rate_output("[27.15, 22.00, 27.15]"), _conflict_key(), pack
    ) == Score(
        AnswerClass.OTHER,
        labels=(ElementLabel.GOLD, ElementLabel.UNKNOWN, ElementLabel.GOLD),
    )
