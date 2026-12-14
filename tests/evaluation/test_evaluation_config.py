import pickle

import pytest

from mbench.evaluation.evaluation_config import (
    BadEvaluationConfig,
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
    load_evaluation_config,
    parse_evaluation_config,
)


def _subject(
    name: str = '"kite-1"',
    model: str = '"lab/kite-1"',
    provider: str = '"host/bf16"',
    path: str = '"sync"',
    card: str = "{ temperature = 0.6, top_p = 0.95 }",
    sampling: str = "{ temperature = 0.6, top_p = 0.95 }",
    request_bytes: str = "400000",
    input_price: str = "0.05",
    output_price: str = "0.16",
    extra: str = "",
) -> str:
    return (
        "[[subjects]]\n"
        f"name = {name}\n"
        f"model = {model}\n"
        f"provider = {provider}\n"
        f"card = {card}\n"
        f"sampling = {sampling}\n"
        f"path = {path}\n"
        f"request_bytes = {request_bytes}\n"
        f"input_price = {input_price}\n"
        f"output_price = {output_price}\n"
        f"{extra}"
    )


OTHER = _subject(
    name='"owl.2"',
    model='"lab/owl-2"',
    provider='"lab"',
    card="{}",
    sampling="{}",
    path='"batch"',
    request_bytes="1800000",
    input_price="2",
    output_price="10",
)


def _rule(
    big: str = '"owl.2"',
    small: str = '["kite-1"]',
    floor: str = "0.1",
    ceiling: str = "0.9",
    alpha: str = "0.05",
    gap: str = "20",
) -> str:
    return (
        "[stopping_rule]\n"
        f"big = {big}\n"
        f"small = {small}\n"
        f"floor = {floor}\n"
        f"ceiling = {ceiling}\n"
        f"alpha = {alpha}\n"
        f"gap = {gap}\n"
    )


GOOD = _subject() + OTHER + _rule()


def _refusal(text: str) -> str:
    with pytest.raises(BadEvaluationConfig) as refused:
        parse_evaluation_config(text)

    return str(refused.value)


def test_the_committed_file_names_five_subjects() -> None:
    subjects = load_evaluation_config().subjects

    assert [(s.name, s.path) for s in subjects] == [
        ("lightning", CallPath.SYNC),
        ("qwen4-35b", CallPath.SYNC),
        ("qwen3.8-flash", CallPath.SYNC),
        ("luna", CallPath.BATCH),
        ("sol", CallPath.BATCH),
    ]


def test_the_committed_file_states_the_stopping_rule() -> None:
    assert load_evaluation_config().stopping_rule == StoppingRule(
        big="sol",
        small=("lightning", "qwen4-35b"),
        floor=0.10,
        ceiling=0.90,
        alpha=0.05,
        gap=20,
    )


@pytest.mark.parametrize(
    ("rule", "refusal"),
    [
        (
            _rule(big='"gpt"'),
            "stopping_rule.big: 'gpt' names no listed Subject",
        ),
        (
            _rule(small='["kite-1", "gpt"]'),
            "stopping_rule.small: 'gpt' names no listed Subject",
        ),
    ],
    ids=["in_big", "in_small"],
)
def test_a_rule_name_that_is_no_subject_is_refused_naming_it(
    rule: str, refusal: str
) -> None:
    assert _refusal(rule + _subject() + OTHER) == refusal


@pytest.mark.parametrize(
    ("rule", "refusal"),
    [
        (
            _rule(small='["kite-1", "owl.2"]'),
            "stopping_rule.small: 'owl.2' is stopping_rule.big too",
        ),
        (
            _rule(small='["kite-1", "kite-1"]'),
            "stopping_rule.small: 'kite-1' is listed twice",
        ),
        (_rule(small="[]"), "stopping_rule.small: needs one or more Subjects"),
        (
            _rule(small='"kite-1"'),
            "stopping_rule.small: must be a list of strings",
        ),
        (_rule(small="[1]"), "stopping_rule.small: must be a list of strings"),
        (_rule(big="1"), "stopping_rule.big: must be a string"),
        (
            _rule(floor="0.9"),
            "stopping_rule.floor: must be below stopping_rule.ceiling",
        ),
        (
            _rule(floor="-0.1"),
            "stopping_rule.floor: needs a share between 0 and 1",
        ),
        (
            _rule(ceiling="1.5"),
            "stopping_rule.ceiling: needs a share between 0 and 1",
        ),
        (
            _rule(ceiling="true"),
            "stopping_rule.ceiling: needs a share between 0 and 1",
        ),
        (
            _rule(alpha="0"),
            "stopping_rule.alpha: needs a number between 0 and 1, both"
            " excluded",
        ),
        (
            _rule(alpha="1"),
            "stopping_rule.alpha: needs a number between 0 and 1, both"
            " excluded",
        ),
        (
            _rule(alpha="nan"),
            "stopping_rule.alpha: needs a number between 0 and 1, both"
            " excluded",
        ),
        (
            _rule(gap="0"),
            "stopping_rule.gap: needs a number of points above 0, at most 100",
        ),
        (
            _rule(gap="101"),
            "stopping_rule.gap: needs a number of points above 0, at most 100",
        ),
        (
            _rule(gap='"20"'),
            "stopping_rule.gap: needs a number of points above 0, at most 100",
        ),
        (_rule() + "beta = 0.2\n", "stopping_rule.beta: unknown field"),
        (_rule().replace("gap = 20\n", ""), "stopping_rule.gap: missing"),
        ("stopping_rule = 1\n", "stopping_rule: must be a table"),
        ("", "stopping_rule: missing"),
    ],
    ids=[
        "big_listed_as_small",
        "small_repeats_a_name",
        "small_empty",
        "small_a_string",
        "small_a_number_list",
        "big_a_number",
        "floor_at_the_ceiling",
        "floor_below_0",
        "ceiling_above_1",
        "ceiling_a_boolean",
        "alpha_0",
        "alpha_1",
        "alpha_nan",
        "gap_0",
        "gap_above_100",
        "gap_a_string",
        "unknown_field",
        "gap_missing",
        "rule_a_number",
        "rule_missing",
    ],
)
def test_a_bad_stopping_rule_is_refused(rule: str, refusal: str) -> None:
    assert _refusal(rule + _subject() + OTHER) == refusal


@pytest.mark.parametrize(
    "request_bytes", ["0", "-1", "1.5", "1.0", "true", '"400000"']
)
def test_a_request_limit_that_is_no_positive_whole_number_is_refused(
    request_bytes: str,
) -> None:
    assert _refusal(_subject(request_bytes=request_bytes)) == (
        "subjects.kite-1.request_bytes: needs a positive whole number"
    )


@pytest.mark.parametrize("field", ["input_price", "output_price"])
@pytest.mark.parametrize("price", ["-0.01", "-1", "nan", "inf", "true", '"1"'])
def test_a_price_that_is_no_number_of_zero_or_more_is_refused(
    field: str, price: str
) -> None:
    assert _refusal(_subject(**{field: price})) == (
        f"subjects.kite-1.{field}: needs a finite number of dollars per"
        " million tokens, zero or more"
    )


def test_a_price_may_be_zero() -> None:
    subject = parse_evaluation_config(
        _subject(input_price="0", output_price="0") + OTHER + _rule()
    ).subjects[0]

    assert (subject.input_price, subject.output_price) == (0, 0)


def test_a_text_gives_its_subjects_in_order_and_its_stopping_rule() -> None:
    assert parse_evaluation_config(GOOD) == EvaluationConfig(
        subjects=(
            SubjectSettings(
                name="kite-1",
                model="lab/kite-1",
                provider="host/bf16",
                card={"temperature": 0.6, "top_p": 0.95},
                sampling={"temperature": 0.6, "top_p": 0.95},
                path=CallPath.SYNC,
                request_bytes=400_000,
                input_price=0.05,
                output_price=0.16,
            ),
            SubjectSettings(
                name="owl.2",
                model="lab/owl-2",
                provider="lab",
                card={},
                sampling={},
                path=CallPath.BATCH,
                request_bytes=1_800_000,
                input_price=2.0,
                output_price=10.0,
            ),
        ),
        stopping_rule=StoppingRule(
            big="owl.2",
            small=("kite-1",),
            floor=0.1,
            ceiling=0.9,
            alpha=0.05,
            gap=20,
        ),
    )


def test_two_subjects_with_one_name_are_refused_naming_it() -> None:
    text = GOOD + _subject(model='"lab/other"')

    assert _refusal(text) == "subjects.name: 'kite-1' names two Subjects"


def test_an_empty_subject_list_is_refused() -> None:
    assert _refusal("subjects = []\n" + _rule()) == (
        "subjects: needs one or more Subjects"
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("judge = 1\n" + GOOD, "judge"),
        (_subject(extra="temperature = 1.0\n"), "subjects.kite-1.temperature"),
    ],
    ids=["top_level", "in_a_subject"],
)
def test_an_unknown_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: unknown field"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (_subject(model='" "'), "subjects.kite-1.model"),
        (_subject(provider='""'), "subjects.kite-1.provider"),
    ],
    ids=["model_a_space", "provider_empty"],
)
def test_a_blank_model_or_provider_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: needs some text"


@pytest.mark.parametrize(
    "name", ["Small", "small_1", "small 1", "", "-small", ".", "..", "smäll"]
)
def test_a_name_that_is_no_slug_is_refused(name: str) -> None:
    assert _refusal(_subject(name=f'"{name}"')) == (
        f"subjects.name: {name!r} needs lowercase letters, digits, dots and"
        " hyphens, starting with a letter or digit"
    )


def test_a_bad_name_is_refused_before_the_fields_it_would_name() -> None:
    assert _refusal(_subject(name='"Small"', path='"async"')) == (
        "subjects.name: 'Small' needs lowercase letters, digits, dots and"
        " hyphens, starting with a letter or digit"
    )


def test_an_unknown_path_is_refused() -> None:
    assert _refusal(_subject(path='"async"')) == (
        "subjects.kite-1.path: unknown path 'async'"
    )


@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        ('subjects = "kite-1"\n', "subjects: must be a list of tables"),
        ("subjects = [1]\n", "subjects: must be a list of tables"),
        (_subject(name="1"), "subjects.name: must be a string"),
        (_subject(model="1"), "subjects.kite-1.model: must be a string"),
        (_subject(card="0.6"), "subjects.kite-1.card: must be a table"),
        (_subject(sampling="[]"), "subjects.kite-1.sampling: must be a table"),
        (
            _subject(card="{ temperature = [0.6] }"),
            "subjects.kite-1.card.temperature: must be a string or a number",
        ),
        (
            _subject(card="{ thinking = true }"),
            "subjects.kite-1.card.thinking: must be a string or a number",
        ),
        (
            _subject(card="{ temperature = nan }"),
            "subjects.kite-1.card.temperature: needs a finite number",
        ),
        ("", "subjects: missing"),
        (
            "[[subjects]]\nmodel = 'lab/kite-1'\n",
            "subjects.name: missing",
        ),
        (
            "[[subjects]]\nname = 'kite-1'\n",
            "subjects.kite-1.model: missing",
        ),
    ],
    ids=[
        "subjects_a_string",
        "subjects_a_number_list",
        "name_a_number",
        "model_a_number",
        "card_a_number",
        "sampling_a_list",
        "card_value_a_list",
        "card_value_a_boolean",
        "card_value_nan",
        "subjects_missing",
        "name_missing",
        "model_missing",
    ],
)
def test_a_field_of_the_wrong_form_is_refused(text: str, refusal: str) -> None:
    assert _refusal(text) == refusal


def test_a_card_and_its_sampling_may_each_hold_what_the_other_lacks() -> None:
    text = _subject(
        card='{ temperature = 0.7, thinking = "on" }',
        sampling="{ temperature = 0.7, seed = 7 }",
    )
    subject = parse_evaluation_config(text + OTHER + _rule()).subjects[0]

    assert subject.card == {"temperature": 0.7, "thinking": "on"}
    assert subject.sampling == {"temperature": 0.7, "seed": 7}


@pytest.mark.parametrize(
    ("sampling", "refusal"),
    [
        (
            "{ temprature = 0.6 }",
            "subjects.kite-1.sampling.temprature: is not a sampling setting"
            " a Subject is sent; one of frequency_penalty, min_p,"
            " presence_penalty, repetition_penalty, seed, temperature, top_a,"
            " top_k, top_p",
        ),
        (
            '{ top_k = "20" }',
            "subjects.kite-1.sampling.top_k: needs an integer",
        ),
    ],
    ids=["no_sampling_name", "wrong_kind"],
)
def test_an_unsendable_sampling_value_is_refused(
    sampling: str, refusal: str
) -> None:
    assert _refusal(_subject(sampling=sampling)) == refusal


@pytest.mark.parametrize(
    ("sampling", "refusal"),
    [
        (
            '{ reasoning_effort = "high" }',
            "subjects.kite-1.sampling.reasoning_effort: is never sent to a"
            " Subject: its reasoning effort is never set",
        ),
        (
            "{ max_tokens = 4096 }",
            "subjects.kite-1.sampling.max_tokens: is never sent to a"
            " Subject: no output cap is sent",
        ),
        (
            "{ max_completion_tokens = 4096 }",
            "subjects.kite-1.sampling.max_completion_tokens: is never sent"
            " to a Subject: no output cap is sent",
        ),
    ],
    ids=["reasoning_effort", "max_tokens", "max_completion_tokens"],
)
def test_a_sampling_value_never_sent_to_a_subject_is_refused(
    sampling: str, refusal: str
) -> None:
    assert _refusal(_subject(sampling=sampling)) == refusal


# The card only records: it may say what the Subject is never sent.
def test_a_card_may_state_a_value_never_sent() -> None:
    subject = parse_evaluation_config(
        _subject(card="{ max_tokens = 32768 }", sampling="{}") + OTHER + _rule()
    ).subjects[0]

    assert subject.card == {"max_tokens": 32768}
    assert subject.sampling == {}


def test_a_subject_s_tables_are_read_only_copies() -> None:
    card = {"temperature": 0.6}
    sampling = {"temperature": 0.6}
    subject = SubjectSettings(
        name="kite-1",
        model="lab/kite-1",
        provider="host/bf16",
        card=card,
        sampling=sampling,
        path=CallPath.SYNC,
        request_bytes=400_000,
        input_price=0.05,
        output_price=0.16,
    )
    card["temperature"] = 1.0
    sampling["temperature"] = 1.0

    with pytest.raises(TypeError):
        subject.card["temperature"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        subject.sampling["temperature"] = 1.0  # type: ignore[index]

    assert subject.card == {"temperature": 0.6}
    assert subject.sampling == {"temperature": 0.6}


# A worker process is handed the config, so it crosses a pickle.
def test_a_config_comes_back_whole_from_a_pickle() -> None:
    config = parse_evaluation_config(GOOD)
    copy = pickle.loads(pickle.dumps(config))

    assert copy == config
    with pytest.raises(TypeError):
        copy.subjects[0].sampling["temperature"] = 1.0


def test_equal_configs_hash_alike() -> None:
    assert hash(parse_evaluation_config(GOOD)) == hash(
        parse_evaluation_config(GOOD)
    )
