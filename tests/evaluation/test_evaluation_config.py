import pytest

from mbench.evaluation.evaluation_config import (
    BadEvaluationConfig,
    CallPath,
    EvaluationConfig,
    SubjectSettings,
    load_evaluation_config,
    parse_evaluation_config,
)


def _subject(
    name: str = '"small-1"',
    model: str = '"lab/small-1"',
    provider: str = '"host/bf16"',
    path: str = '"sync"',
    extra: str = "",
) -> str:
    return (
        "[[subjects]]\n"
        f"name = {name}\n"
        f"model = {model}\n"
        f"provider = {provider}\n"
        f"path = {path}\n"
        f"{extra}"
    )


GOOD = _subject() + _subject(
    name='"big.2"', model='"lab/big-2"', provider='"lab"', path='"batch"'
)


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


def test_a_text_gives_its_subjects_in_order() -> None:
    assert parse_evaluation_config(GOOD) == EvaluationConfig(
        subjects=(
            SubjectSettings(
                name="small-1",
                model="lab/small-1",
                provider="host/bf16",
                path=CallPath.SYNC,
            ),
            SubjectSettings(
                name="big.2",
                model="lab/big-2",
                provider="lab",
                path=CallPath.BATCH,
            ),
        )
    )


def test_two_subjects_with_one_name_are_refused_naming_it() -> None:
    text = GOOD + _subject(model='"lab/other"')

    assert _refusal(text) == "subjects.name: 'small-1' names two Subjects"


def test_an_empty_subject_list_is_refused() -> None:
    assert _refusal("subjects = []\n") == (
        "subjects: needs one or more Subjects"
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("judge = 1\n" + GOOD, "judge"),
        (_subject(extra="temperature = 1.0\n"), "subjects.small-1.temperature"),
    ],
    ids=["top_level", "in_a_subject"],
)
def test_an_unknown_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: unknown field"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (_subject(model='" "'), "subjects.small-1.model"),
        (_subject(provider='""'), "subjects.small-1.provider"),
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
        "subjects.small-1.path: unknown path 'async'"
    )


@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        ('subjects = "small-1"\n', "subjects: must be a list of tables"),
        ("subjects = [1]\n", "subjects: must be a list of tables"),
        (_subject(name="1"), "subjects.name: must be a string"),
        (_subject(model="1"), "subjects.small-1.model: must be a string"),
        ("", "subjects: missing"),
        (
            "[[subjects]]\nmodel = 'lab/small-1'\n",
            "subjects.name: missing",
        ),
        (
            "[[subjects]]\nname = 'small-1'\n",
            "subjects.small-1.model: missing",
        ),
    ],
    ids=[
        "subjects_a_string",
        "subjects_a_number_list",
        "name_a_number",
        "model_a_number",
        "subjects_missing",
        "name_missing",
        "model_missing",
    ],
)
def test_a_field_of_the_wrong_form_is_refused(text: str, refusal: str) -> None:
    assert _refusal(text) == refusal
