import datetime
import pickle
from dataclasses import replace
from pathlib import Path

import pytest

from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import (
    CELL_AXES,
    BadConfig,
    Band,
    BenchmarkConfig,
    BrokerSettings,
    Cell,
    ChallengeNumbers,
    ContextTexts,
    CueWeights,
    DateRange,
    Grid,
    Tiers,
    UnknownLevel,
    load_config,
    parse_config,
)
from mbench.packs.lookup import UnknownPack

COMMITTED = Path(__file__).resolve().parent.parent / "benchmark.toml"


FIRST_DATE = "[2025-03-01, 2025-03-31]"

# The graph twin's format note, word for word as the design doc words it.
FORMAT_NOTE = (
    "The memory below is a graph, written as one block per conversation,"
    " oldest first. Each block is a JSON object: the conversation's `id` and"
    " `date`, and the `edges` that conversation added. Each edge is"
    ' `{"source": …, "relation": …, "target": …}`. A node is written in full'
    ' wherever it appears: an entity as `{"type", "id"}`, a value as'
    ' `{"id", "value"}`, a conversation as `{"id", "date"}`. A value node is'
    " one value as stated in the conversation that added it; a value stated"
    " later for the same entity and relation is a new node. The relation"
    " `saidIn` means a value was stated again, unchanged, in that"
    " conversation. Entity and value ids are internal labels: conversations"
    " and questions name an entity by its values. Two values added for the"
    " same entity and relation in one conversation were both stated there,"
    " and neither replaces the other."
)


def _document(
    pack: str = '"finance"',
    edges: str = "[2, 5, 9]",
    mix: str = "[1, 3]",
    num_sessions: str | None = "[4, 8]",
    first_date: str | None = FIRST_DATE,
    backbone_draws: str | None = "5",
    update_slots: str | None = "8",
    init_slots: str | None = "6",
    double_disclosure_slots: str | None = "2",
    near_edits: str | None = "3",
    far_holders: str | None = "3",
    decoy_bindings: str | None = "3",
    decoy_radius: str | None = "1",
    lure_update_probability: str | None = "0.5",
    lure_rebuilds: str | None = "1",
    restarts: str | None = "3",
    event_cue_weight: str | None = "3",
    coarse_cue_weight: str | None = "2",
    exact_cue_weight: str | None = "1",
    exact_cue_share: str | None = "0.2",
    format_note: str | None = '"Read the blocks."',
    model: str | None = '"lab/model-1"',
    provider: str | None = '"host/fp8"',
    sampling: str | None = '{ temperature = 1.3, reasoning_effort = "low" }',
    disclosures_per_turn: str | None = "3",
    turn_regenerations: str | None = "3",
    session_rerenders: str | None = "2",
    soft_retries: str | None = "2",
    **axes: str | None,
) -> str:
    # A field given as None is left out of the text.
    grid = {"num_sessions": num_sessions, **AXES, **axes}
    challenge = "".join(
        f"{field} = {value}\n"
        for field, value in (
            ("first_date", first_date),
            ("backbone_draws", backbone_draws),
            ("update_slots", update_slots),
            ("init_slots", init_slots),
            ("double_disclosure_slots", double_disclosure_slots),
            ("near_edits", near_edits),
            ("far_holders", far_holders),
            ("decoy_bindings", decoy_bindings),
            ("decoy_radius", decoy_radius),
            ("lure_update_probability", lure_update_probability),
            ("lure_rebuilds", lure_rebuilds),
            ("restarts", restarts),
            ("event_cue_weight", event_cue_weight),
            ("coarse_cue_weight", coarse_cue_weight),
            ("exact_cue_weight", exact_cue_weight),
            ("exact_cue_share", exact_cue_share),
        )
        if value is not None
    )
    texts = "" if format_note is None else f"format_note = {format_note}\n"
    broker = "".join(
        f"{field} = {value}\n"
        for field, value in (
            ("model", model),
            ("provider", provider),
            ("sampling", sampling),
            ("disclosures_per_turn", disclosures_per_turn),
            ("turn_regenerations", turn_regenerations),
            ("session_rerenders", session_rerenders),
            ("soft_retries", soft_retries),
        )
        if value is not None
    )
    return (
        f"pack = {pack}\n"
        f"[tiers]\nedges = {edges}\nmix = {mix}\n"
        f"[texts]\n{texts}"
        f"[broker]\n{broker}"
        f"[challenge]\n{challenge}"
        "[grid]\n"
        + "".join(
            f"{field} = {value}\n"
            for field, value in grid.items()
            if value is not None
        )
    )


# The grid's fields beside num_sessions, as GOOD states them.
AXES = {
    "versions": "[1, 4]",
    "mode": '["latest", "dated"]',
    "lures": "[0, 2]",
    "status": '["answerable", "absent"]',
    "hops": "[1]",
    "m": "3",
}
GOOD = _document()
GOOD_GRID = Grid(
    num_sessions=(4, 8),
    versions=(1, 4),
    mode=(Mode.LATEST, Mode.DATED),
    lures=(0, 2),
    status=(Status.ANSWERABLE, Status.ABSENT),
    hops=(1,),
    m=3,
)
GOOD_CHALLENGE = ChallengeNumbers(
    first_date=DateRange(datetime.date(2025, 3, 1), datetime.date(2025, 3, 31)),
    backbone_draws=5,
    update_slots=8,
    init_slots=6,
    double_disclosure_slots=2,
    near_edits=3,
    far_holders=3,
    decoy_bindings=3,
    decoy_radius=1,
    lure_update_probability=0.5,
    lure_rebuilds=1,
    restarts=3,
    cue_weights=CueWeights(event=3, coarse=2, exact=1, exact_share=0.2),
)
GOOD_TEXTS = ContextTexts(format_note="Read the blocks.")
GOOD_BROKER = BrokerSettings(
    model="lab/model-1",
    provider="host/fp8",
    sampling={"temperature": 1.3, "reasoning_effort": "low"},
    disclosures_per_turn=3,
    turn_regenerations=3,
    session_rerenders=2,
    soft_retries=2,
)

# Three levels of num_sessions, and the levels the grid is designed with.
FULL = _document(
    num_sessions="[4, 8, 12]",
    versions="[1, 2, 4]",
    mode='["latest", "dated"]',
    lures="[0, 1, 2]",
    status='["answerable", "conflicting", "absent"]',
    hops="[0, 1]",
)


def _refusal(text: str) -> str:
    with pytest.raises(BadConfig) as refused:
        parse_config(text)

    return str(refused.value)


def _tiers_refusal(edges: tuple[int, ...], mix: tuple[int, ...]) -> str:
    with pytest.raises(BadConfig) as refused:
        Tiers(edges=edges, mix=mix)

    return str(refused.value)


# Only that it loads: its numbers are placeholders, changed without a test.
def test_the_committed_file_loads() -> None:
    assert isinstance(load_config(COMMITTED), BenchmarkConfig)


def test_the_committed_format_note_is_written_out_word_for_word() -> None:
    assert load_config(COMMITTED).texts.format_note == FORMAT_NOTE


def test_the_committed_broker_names_its_model_sampling_and_counts() -> None:
    assert load_config(COMMITTED).broker == BrokerSettings(
        model="deepseek/deepseek-v4-flash",
        provider="deepinfra/fp8",
        sampling={"temperature": 1.3},
        disclosures_per_turn=3,
        turn_regenerations=3,
        session_rerenders=2,
        soft_retries=2,
    )


def test_a_text_gives_its_config() -> None:
    assert parse_config(GOOD) == BenchmarkConfig(
        pack="finance",
        tiers=Tiers(edges=(2, 5, 9), mix=(1, 3)),
        grid=GOOD_GRID,
        challenge=GOOD_CHALLENGE,
        texts=GOOD_TEXTS,
        broker=GOOD_BROKER,
    )


def test_every_level_of_every_axis_gives_324_cells() -> None:
    assert len(parse_config(FULL).grid.cells()) == 324


def test_cells_come_in_the_order_the_axes_and_their_levels_are_listed() -> None:
    grid = parse_config(
        _document(
            num_sessions="[4, 8]",
            versions="[4]",
            mode='["dated", "latest"]',
            lures="[2, 0]",
            status='["absent"]',
            hops="[1, 0]",
        )
    ).grid

    # Every int field holds values the others don't, so a swap shows.
    def cell(num_sessions: int, mode: Mode, lures: int, hops: int) -> Cell:
        spec = ChallengeSpec(
            versions=4, mode=mode, lures=lures, status=Status.ABSENT, hops=hops
        )
        return Cell(num_sessions=num_sessions, spec=spec)

    assert grid.cells() == (
        cell(4, Mode.DATED, 2, 1),
        cell(4, Mode.DATED, 2, 0),
        cell(4, Mode.DATED, 0, 1),
        cell(4, Mode.DATED, 0, 0),
        cell(4, Mode.LATEST, 2, 1),
        cell(4, Mode.LATEST, 2, 0),
        cell(4, Mode.LATEST, 0, 1),
        cell(4, Mode.LATEST, 0, 0),
        cell(8, Mode.DATED, 2, 1),
        cell(8, Mode.DATED, 2, 0),
        cell(8, Mode.DATED, 0, 1),
        cell(8, Mode.DATED, 0, 0),
        cell(8, Mode.LATEST, 2, 1),
        cell(8, Mode.LATEST, 2, 0),
        cell(8, Mode.LATEST, 0, 1),
        cell(8, Mode.LATEST, 0, 0),
    )


def test_a_config_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        BenchmarkConfig(
            pack="lamps",
            tiers=Tiers(edges=(2, 5, 9), mix=(1, 3)),
            grid=replace(GOOD_GRID, num_sessions=(6,)),
            challenge=GOOD_CHALLENGE,
            texts=GOOD_TEXTS,
            broker=GOOD_BROKER,
        )

    assert refused.value.field == "grid.num_sessions"


def test_a_grid_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        replace(GOOD_GRID, hops=(1, 1))

    assert refused.value.field == "grid.hops"


# The tiers check their own rules, as generation takes them without a config.
@pytest.mark.parametrize(
    "edges",
    [(2, 5, 5), (2, 9, 5)],
    ids=["repeated", "decreasing"],
)
def test_edges_not_strictly_increasing_are_refused(
    edges: tuple[int, ...],
) -> None:
    assert _tiers_refusal(edges, mix=(1, 3)) == (
        "tiers.edges: not strictly increasing"
    )


@pytest.mark.parametrize(
    "edges",
    [(2, 5), (2, 5, 9, 12)],
    ids=["too_few", "too_many"],
)
def test_edges_not_one_more_than_the_mix_are_refused(
    edges: tuple[int, ...],
) -> None:
    assert _tiers_refusal(edges, mix=(1, 3)) == (
        "tiers.edges: needs 3 edges, one more than mix"
    )


# No edge below zero and each above the one before keeps the short band's
# upper edge above zero, so that rule needs no input of its own.
def test_a_negative_edge_is_refused() -> None:
    assert _tiers_refusal((-2, 5, 9), mix=(1, 3)) == (
        "tiers.edges: a band starts below zero"
    )


def test_an_edge_at_zero_opens_the_short_band() -> None:
    assert Tiers(edges=(0, 5, 9), mix=(1, 3)).band(0) == Band(0, 5)


@pytest.mark.parametrize(
    ("mix", "edges"),
    [((0, 4), (2, 5, 9)), ((-1, 5), (2, 5, 9)), ((), (2,))],
    ids=["zero_share", "negative_share", "no_shares"],
)
def test_a_mix_without_only_positive_shares_is_refused(
    mix: tuple[int, ...], edges: tuple[int, ...]
) -> None:
    assert _tiers_refusal(edges, mix) == (
        "tiers.mix: needs one or more positive shares"
    )


@pytest.mark.parametrize(
    ("num_sessions", "problem"),
    [
        ("[4, 6]", "every level must be a positive multiple of 4"),
        ("[0]", "every level must be a positive multiple of 4"),
        ("[-4]", "every level must be a positive multiple of 4"),
        ("[]", "needs one or more levels"),
        ("[4, 8, 4]", "a level is repeated"),
    ],
    ids=["not_a_multiple", "zero", "negative", "none", "repeated"],
)
def test_levels_not_distinct_positive_multiples_of_the_mix_are_refused(
    num_sessions: str, problem: str
) -> None:
    assert _refusal(_document(num_sessions=num_sessions)) == (
        f"grid.num_sessions: {problem}"
    )


@pytest.mark.parametrize(
    ("field", "levels", "problem"),
    [
        ("versions", "[1, 3]", "unknown level 3"),
        ("versions", "[0]", "unknown level 0"),
        ("mode", '["latest", "sideways"]', "unknown level 'sideways'"),
        ("lures", "[-1]", "unknown level -1"),
        ("status", '["Answerable"]', "unknown level 'Answerable'"),
        ("hops", "[0, 2]", "unknown level 2"),
    ],
    ids=[
        "versions_between",
        "versions_zero",
        "mode",
        "lures_negative",
        "status_capitalised",
        "hops_two",
    ],
)
def test_an_unknown_level_is_refused(
    field: str, levels: str, problem: str
) -> None:
    assert _refusal(_document(**{field: levels})) == f"grid.{field}: {problem}"


@pytest.mark.parametrize(
    "field", ["versions", "mode", "lures", "status", "hops"]
)
def test_an_axis_with_no_level_is_refused(field: str) -> None:
    assert _refusal(_document(**{field: "[]"})) == (
        f"grid.{field}: needs one or more levels"
    )


@pytest.mark.parametrize(
    ("field", "levels"),
    [
        ("versions", "[1, 4, 1]"),
        ("mode", '["dated", "dated"]'),
        ("lures", "[2, 2]"),
        ("status", '["absent", "answerable", "absent"]'),
        ("hops", "[0, 0]"),
    ],
)
def test_a_level_given_twice_is_refused(field: str, levels: str) -> None:
    assert _refusal(_document(**{field: levels})) == (
        f"grid.{field}: a level is repeated"
    )


@pytest.mark.parametrize(
    "levels", ["[8, 4]", "[4, 12, 8]"], ids=["decreasing", "unsorted"]
)
def test_num_sessions_not_strictly_increasing_is_refused(levels: str) -> None:
    assert _refusal(_document(num_sessions=levels)) == (
        "grid.num_sessions: not strictly increasing"
    )


def test_m_below_one_is_refused() -> None:
    assert _refusal(_document(m="0")) == (
        "grid.m: needs 1 or more tasks per cell"
    )


def test_one_task_per_cell_is_enough() -> None:
    assert parse_config(_document(m="1")).grid.m == 1


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (GOOD.replace('pack = "finance"\n', ""), "pack"),
        (GOOD.replace("edges = [2, 5, 9]\n", ""), "tiers.edges"),
        (GOOD.replace("mix = [1, 3]\n", ""), "tiers.mix"),
        (_document(num_sessions=None), "grid.num_sessions"),
        (_document(versions=None), "grid.versions"),
        (_document(mode=None), "grid.mode"),
        (_document(lures=None), "grid.lures"),
        (_document(status=None), "grid.status"),
        (_document(hops=None), "grid.hops"),
        (_document(m=None), "grid.m"),
        (_document(first_date=None), "challenge.first_date"),
        (_document(backbone_draws=None), "challenge.backbone_draws"),
        (_document(update_slots=None), "challenge.update_slots"),
        (_document(init_slots=None), "challenge.init_slots"),
        (
            _document(double_disclosure_slots=None),
            "challenge.double_disclosure_slots",
        ),
        (_document(near_edits=None), "challenge.near_edits"),
        (_document(far_holders=None), "challenge.far_holders"),
        (_document(decoy_bindings=None), "challenge.decoy_bindings"),
        (_document(decoy_radius=None), "challenge.decoy_radius"),
        (
            _document(lure_update_probability=None),
            "challenge.lure_update_probability",
        ),
        (_document(lure_rebuilds=None), "challenge.lure_rebuilds"),
        (_document(restarts=None), "challenge.restarts"),
        (_document(event_cue_weight=None), "challenge.event_cue_weight"),
        (_document(coarse_cue_weight=None), "challenge.coarse_cue_weight"),
        (_document(exact_cue_weight=None), "challenge.exact_cue_weight"),
        (_document(exact_cue_share=None), "challenge.exact_cue_share"),
        (_document(format_note=None), "texts.format_note"),
        (
            _document(format_note=None).replace("[texts]\n", ""),
            "texts",
        ),
        (_document(model=None), "broker.model"),
        (_document(provider=None), "broker.provider"),
        (_document(sampling=None), "broker.sampling"),
        (_document(disclosures_per_turn=None), "broker.disclosures_per_turn"),
        (_document(turn_regenerations=None), "broker.turn_regenerations"),
        (_document(session_rerenders=None), "broker.session_rerenders"),
        (_document(soft_retries=None), "broker.soft_retries"),
        (
            _document(
                model=None,
                provider=None,
                sampling=None,
                disclosures_per_turn=None,
                turn_regenerations=None,
                session_rerenders=None,
                soft_retries=None,
            ).replace("[broker]\n", ""),
            "broker",
        ),
        (
            _document(
                first_date=None,
                backbone_draws=None,
                update_slots=None,
                init_slots=None,
                double_disclosure_slots=None,
                near_edits=None,
                far_holders=None,
                decoy_bindings=None,
                decoy_radius=None,
                lure_update_probability=None,
                lure_rebuilds=None,
                restarts=None,
                event_cue_weight=None,
                coarse_cue_weight=None,
                exact_cue_weight=None,
                exact_cue_share=None,
            ).replace("[challenge]\n", ""),
            "challenge",
        ),
        (GOOD.split("[grid]")[0], "grid"),
        (
            GOOD.replace("[tiers]\nedges = [2, 5, 9]\nmix = [1, 3]\n", ""),
            "tiers",
        ),
        # Every field is read before the tiers check their rules.
        (
            _document(edges="[2, 9, 5]", num_sessions=None),
            "grid.num_sessions",
        ),
    ],
    ids=[
        "pack",
        "edges",
        "mix",
        "num_sessions",
        "versions",
        "mode",
        "lures",
        "status",
        "hops",
        "m",
        "first_date",
        "backbone_draws",
        "update_slots",
        "init_slots",
        "double_disclosure_slots",
        "near_edits",
        "far_holders",
        "decoy_bindings",
        "decoy_radius",
        "lure_update_probability",
        "lure_rebuilds",
        "restarts",
        "event_cue_weight",
        "coarse_cue_weight",
        "exact_cue_weight",
        "exact_cue_share",
        "format_note",
        "texts",
        "model",
        "provider",
        "sampling",
        "disclosures_per_turn",
        "turn_regenerations",
        "session_rerenders",
        "soft_retries",
        "broker",
        "challenge",
        "grid",
        "tiers",
        "num_sessions_beside_bad_tiers",
    ],
)
def test_a_missing_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: missing"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (_document(pack="4"), "pack"),
        (_document(edges='"2, 5, 9"'), "tiers.edges"),
        (_document(edges="[2.0, 5, 9]"), "tiers.edges"),
        (_document(mix="[true, 3]"), "tiers.mix"),
        (_document(num_sessions='["4"]'), "grid.num_sessions"),
        (_document(versions="[true]"), "grid.versions"),
        (_document(mode="[1]"), "grid.mode"),
        (_document(status='"absent"'), "grid.status"),
        (_document(m="[3]"), "grid.m"),
        (_document(m="3.0"), "grid.m"),
        (_document(m="true"), "grid.m"),
        (_document(first_date="2025-03-01"), "challenge.first_date"),
        (_document(first_date="[2025-03-01]"), "challenge.first_date"),
        (_document(first_date="[1, 31]"), "challenge.first_date"),
        (
            _document(first_date="[2025-03-01T09:00:00, 2025-03-31]"),
            "challenge.first_date",
        ),
        (_document(backbone_draws="5.0"), "challenge.backbone_draws"),
        (_document(update_slots="[8]"), "challenge.update_slots"),
        (
            _document(lure_update_probability='"0.5"'),
            "challenge.lure_update_probability",
        ),
        (
            _document(lure_update_probability="true"),
            "challenge.lure_update_probability",
        ),
        (_document(lure_rebuilds="1.0"), "challenge.lure_rebuilds"),
        (_document(restarts="3.0"), "challenge.restarts"),
        (_document(coarse_cue_weight='"2"'), "challenge.coarse_cue_weight"),
        (_document(exact_cue_share="true"), "challenge.exact_cue_share"),
        (_document(format_note="3"), "texts.format_note"),
        (_document(model="3"), "broker.model"),
        (_document(provider='["host"]'), "broker.provider"),
        (_document(sampling="1.3"), "broker.sampling"),
        (
            _document(disclosures_per_turn="3.0"),
            "broker.disclosures_per_turn",
        ),
        (_document(turn_regenerations="true"), "broker.turn_regenerations"),
        (_document(session_rerenders='"2"'), "broker.session_rerenders"),
        (_document(soft_retries="2.0"), "broker.soft_retries"),
        (
            'texts = "Read the blocks."\n'
            + _document(format_note=None).replace("[texts]\n", ""),
            "texts",
        ),
        (
            GOOD.replace(
                "[tiers]\nedges = [2, 5, 9]\nmix = [1, 3]\n", "tiers = 3\n"
            ),
            "tiers",
        ),
        ("grid = []\n" + GOOD.split("[grid]")[0], "grid"),
    ],
    ids=[
        "pack_not_text",
        "edges_not_a_list",
        "edge_a_float",
        "share_a_bool",
        "level_text",
        "versions_level_a_bool",
        "mode_level_a_number",
        "status_not_a_list",
        "m_a_list",
        "m_a_float",
        "m_a_bool",
        "first_date_not_a_list",
        "first_date_one_date",
        "first_date_numbers",
        "first_date_a_time",
        "backbone_draws_a_float",
        "update_slots_a_list",
        "lure_update_probability_text",
        "lure_update_probability_a_bool",
        "lure_rebuilds_a_float",
        "restarts_a_float",
        "coarse_cue_weight_text",
        "exact_cue_share_a_bool",
        "format_note_a_number",
        "model_a_number",
        "provider_a_list",
        "sampling_not_a_table",
        "disclosures_per_turn_a_float",
        "turn_regenerations_a_bool",
        "session_rerenders_text",
        "soft_retries_a_float",
        "texts_not_a_table",
        "tiers_not_a_table",
        "grid_not_a_table",
    ],
)
def test_a_mistyped_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text).startswith(f"{field}: must be ")


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("seed = 3\n" + GOOD, "seed"),
        (GOOD.replace("mix = [1, 3]\n", "mix = [1, 3]\nm = 3\n"), "tiers.m"),
        (GOOD + "recall = [1, 2]\n", "grid.recall"),
        (
            GOOD.replace("[challenge]\n", "[challenge]\nseed = 3\n"),
            "challenge.seed",
        ),
        (
            GOOD.replace("[texts]\n", '[texts]\nintro = "Read on."\n'),
            "texts.intro",
        ),
        (
            GOOD.replace("[broker]\n", "[broker]\nretries = 3\n"),
            "broker.retries",
        ),
    ],
    ids=[
        "top_level",
        "in_tiers",
        "in_grid",
        "in_challenge",
        "in_texts",
        "in_broker",
    ],
)
def test_an_unknown_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: unknown field"


@pytest.mark.parametrize(
    "note",
    ['""', '" "', '"""\n\n\t\n"""'],
    ids=["empty", "a_space", "blank_lines"],
)
def test_a_format_note_with_no_text_is_refused(note: str) -> None:
    assert _refusal(_document(format_note=note)) == (
        "texts.format_note: needs some text"
    )


def test_a_format_note_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        ContextTexts(format_note=" ")

    assert refused.value.field == "texts.format_note"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (_document(model='""'), "broker.model"),
        (_document(model='" "'), "broker.model"),
        (_document(provider='""'), "broker.provider"),
    ],
    ids=["model_empty", "model_a_space", "provider_empty"],
)
def test_a_broker_name_with_no_text_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: needs some text"


# A request can't carry them: JSON has no infinity and no NaN.
@pytest.mark.parametrize("number", ["inf", "-inf", "nan"])
def test_a_sampling_value_not_finite_is_refused(number: str) -> None:
    assert _refusal(_document(sampling=f"{{ temperature = {number} }}")) == (
        "broker.sampling.temperature: needs a finite number"
    )


def test_an_empty_sampling_table_loads() -> None:
    assert parse_config(_document(sampling="{}")).broker.sampling == {}


# A whole number is a number too, as TOML writes `1` and `1.0` apart.
def test_a_sampling_value_of_each_kind_loads() -> None:
    sampling = (
        '{ temperature = 1, min_p = 0.05, seed = 7, reasoning_effort = "max" }'
    )

    assert parse_config(_document(sampling=sampling)).broker.sampling == {
        "temperature": 1,
        "min_p": 0.05,
        "seed": 7,
        "reasoning_effort": "max",
    }


# Whatever is not on the table, a typo or a name that pins or sends the call.
@pytest.mark.parametrize("name", ["temprature", "model", "server_url", "stop"])
def test_a_name_that_is_not_a_sampling_setting_is_refused(name: str) -> None:
    assert _refusal(_document(sampling=f"{{ {name} = 1 }}")) == (
        f"broker.sampling.{name}: is not a sampling setting; one of "
        "frequency_penalty, max_completion_tokens, max_tokens, min_p, "
        "presence_penalty, reasoning_effort, repetition_penalty, seed, "
        "temperature, top_a, top_k, top_p"
    )


@pytest.mark.parametrize(
    ("sampling", "field", "problem"),
    [
        ('{ temperature = "hot" }', "temperature", "needs a number"),
        ("{ top_p = true }", "top_p", "needs a number"),
        (
            "{ frequency_penalty = [0.5] }",
            "frequency_penalty",
            "needs a number",
        ),
        ("{ top_k = 1.5 }", "top_k", "needs an integer"),
        ("{ seed = 2.0 }", "seed", "needs an integer"),
        ('{ max_tokens = "5" }', "max_tokens", "needs an integer"),
        (
            "{ max_completion_tokens = false }",
            "max_completion_tokens",
            "needs an integer",
        ),
        (
            '{ reasoning_effort = "bogus" }',
            "reasoning_effort",
            "needs one of none, minimal, low, medium, high, xhigh, max",
        ),
        (
            "{ reasoning_effort = 1 }",
            "reasoning_effort",
            "needs one of none, minimal, low, medium, high, xhigh, max",
        ),
    ],
    ids=[
        "number_as_text",
        "number_as_a_bool",
        "number_as_a_list",
        "integer_as_a_fraction",
        "integer_as_a_whole_float",
        "integer_as_text",
        "integer_as_a_bool",
        "effort_unknown",
        "effort_a_number",
    ],
)
def test_a_sampling_value_of_the_wrong_kind_is_refused(
    sampling: str, field: str, problem: str
) -> None:
    assert _refusal(_document(sampling=sampling)) == (
        f"broker.sampling.{field}: {problem}"
    )


@pytest.mark.parametrize(
    ("field", "below", "problem"),
    [
        ("disclosures_per_turn", "0", "needs 1 or more disclosures"),
        ("turn_regenerations", "-1", "needs 0 or more regenerations"),
        ("session_rerenders", "-1", "needs 0 or more re-renders"),
        ("soft_retries", "-1", "needs 0 or more retries"),
    ],
)
def test_a_broker_count_below_its_least_is_refused(
    field: str, below: str, problem: str
) -> None:
    assert _refusal(_document(**{field: below})) == f"broker.{field}: {problem}"


def test_each_broker_count_at_its_least_loads() -> None:
    text = _document(
        disclosures_per_turn="1",
        turn_regenerations="0",
        session_rerenders="0",
        soft_retries="0",
    )

    assert parse_config(text).broker == replace(
        GOOD_BROKER,
        disclosures_per_turn=1,
        turn_regenerations=0,
        session_rerenders=0,
        soft_retries=0,
    )


def test_a_broker_count_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        replace(GOOD_BROKER, soft_retries=-1)

    assert refused.value.field == "broker.soft_retries"


def test_a_broker_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        replace(
            GOOD_BROKER,
            sampling={"temperature": ["1.3"]},  # type: ignore[dict-item]
        )

    assert refused.value.field == "broker.sampling.temperature"


def test_the_sampling_values_cannot_be_changed_after_building() -> None:
    sampling = {"temperature": 1.3}
    broker = replace(GOOD_BROKER, sampling=sampling)
    sampling["temperature"] = 0.2

    with pytest.raises(TypeError):
        broker.sampling["temperature"] = 0.2  # type: ignore[index]

    assert broker.sampling == {"temperature": 1.3}


# A worker process is handed the config, so it crosses a pickle.
def test_a_broker_comes_back_whole_from_a_pickle() -> None:
    copy = pickle.loads(pickle.dumps(GOOD_BROKER))

    assert copy == GOOD_BROKER
    with pytest.raises(TypeError):
        copy.sampling["temperature"] = 0.2


def test_equal_configs_hash_alike() -> None:
    assert hash(parse_config(GOOD)) == hash(parse_config(GOOD))


# The pack lookup's own tests pin its message; here only that it is the cause.
def test_a_pack_no_concrete_pack_has_is_refused() -> None:
    with pytest.raises(BadConfig) as refused:
        parse_config(_document(pack='"kites"'))

    assert refused.value.field == "pack"
    assert isinstance(refused.value.__cause__, UnknownPack)


def test_a_first_date_range_ending_before_it_starts_is_refused() -> None:
    assert _refusal(_document(first_date="[2025-03-02, 2025-03-01]")) == (
        "challenge.first_date: ends before it starts"
    )


def test_a_first_date_range_of_one_day_loads() -> None:
    day = datetime.date(2025, 3, 1)
    config = parse_config(_document(first_date="[2025-03-01, 2025-03-01]"))

    assert config.challenge.first_date == DateRange(day, day)


@pytest.mark.parametrize("draws", ["0", "-1"])
def test_a_backbone_cap_below_one_is_refused(draws: str) -> None:
    assert _refusal(_document(backbone_draws=draws)) == (
        "challenge.backbone_draws: needs 1 or more draws"
    )


def test_a_cap_of_one_backbone_draw_loads() -> None:
    config = parse_config(_document(backbone_draws="1"))

    assert config.challenge.backbone_draws == 1


@pytest.mark.parametrize("edits", ["0", "-1"])
def test_fewer_than_one_near_edit_is_refused(edits: str) -> None:
    assert _refusal(_document(near_edits=edits)) == (
        "challenge.near_edits: needs 1 or more edits"
    )


def test_the_near_edits_a_lure_tries_load() -> None:
    config = parse_config(_document(near_edits="1"))

    assert config.challenge.near_edits == 1


def test_a_negative_count_of_far_holders_is_refused() -> None:
    assert _refusal(_document(far_holders="-1")) == (
        "challenge.far_holders: needs 0 or more holders"
    )


def test_no_far_holder_tried_loads() -> None:
    # Every hops 1 lure then takes a fresh holder at once.
    config = parse_config(_document(far_holders="0"))

    assert config.challenge.far_holders == 0


def test_a_negative_count_of_decoy_bindings_is_refused() -> None:
    assert _refusal(_document(decoy_bindings="-1")) == (
        "challenge.decoy_bindings: needs 0 or more bindings"
    )


def test_no_far_binding_tried_loads() -> None:
    config = parse_config(_document(decoy_bindings="0"))

    assert config.challenge.decoy_bindings == 0


def test_a_negative_decoy_radius_is_refused() -> None:
    assert _refusal(_document(decoy_radius="-1")) == (
        "challenge.decoy_radius: needs 0 or more hops"
    )


def test_a_decoy_radius_of_zero_loads() -> None:
    # Decoys then keep off only the paths themselves.
    config = parse_config(_document(decoy_radius="0"))

    assert config.challenge.decoy_radius == 0


@pytest.mark.parametrize("probability", ["-0.1", "1.5", "nan"])
def test_a_lure_update_probability_off_zero_to_one_is_refused(
    probability: str,
) -> None:
    assert _refusal(_document(lure_update_probability=probability)) == (
        "challenge.lure_update_probability: needs a probability from 0 to 1"
    )


@pytest.mark.parametrize(
    ("text", "probability"), [("0", 0.0), ("1", 1.0), ("0.25", 0.25)]
)
def test_a_lure_update_probability_loads_as_a_float(
    text: str, probability: float
) -> None:
    config = parse_config(_document(lure_update_probability=text))

    assert config.challenge.lure_update_probability == probability
    assert isinstance(config.challenge.lure_update_probability, float)


def test_a_negative_count_of_lure_rebuilds_is_refused() -> None:
    assert _refusal(_document(lure_rebuilds="-1")) == (
        "challenge.lure_rebuilds: needs 0 or more rebuilds"
    )


def test_no_lure_rebuild_loads() -> None:
    config = parse_config(_document(lure_rebuilds="0"))

    assert config.challenge.lure_rebuilds == 0


def test_a_negative_count_of_restarts_is_refused() -> None:
    assert _refusal(_document(restarts="-1")) == (
        "challenge.restarts: needs 0 or more restarts"
    )


def test_no_restart_loads() -> None:
    config = parse_config(_document(restarts="0"))

    assert config.challenge.restarts == 0


def test_the_slot_counts_load_per_kind() -> None:
    config = parse_config(
        _document(update_slots="9", init_slots="7", double_disclosure_slots="3")
    )

    assert (
        config.challenge.update_slots,
        config.challenge.init_slots,
        config.challenge.double_disclosure_slots,
    ) == (9, 7, 3)


# GOOD's grid at its hardest is versions 4, lures 2 and hops 1. Updates:
# three to reach four versions from one, plus one per lure. INITs: per lure,
# one for the lure and one for its holder. A double disclosure only for a
# conflicting status, which GOOD leaves out.
CONFLICTING_TOO = '["answerable", "conflicting"]'


@pytest.mark.parametrize(
    ("text", "field", "least"),
    [
        (_document(update_slots="5"), "update_slots", 5),
        (_document(init_slots="4"), "init_slots", 4),
        (_document(double_disclosure_slots="0"), "double_disclosure_slots", 0),
        (
            _document(double_disclosure_slots="1", status=CONFLICTING_TOO),
            "double_disclosure_slots",
            1,
        ),
    ],
    ids=[
        "update",
        "init",
        "double_disclosure",
        "double_disclosure_conflicting",
    ],
)
def test_the_least_slot_counts_the_grids_cells_need_load(
    text: str, field: str, least: int
) -> None:
    config = parse_config(text)

    assert getattr(config.challenge, field) == least


@pytest.mark.parametrize(
    ("text", "field", "least"),
    [
        (_document(update_slots="4"), "update_slots", 5),
        (_document(init_slots="3"), "init_slots", 4),
        (
            _document(double_disclosure_slots="0", status=CONFLICTING_TOO),
            "double_disclosure_slots",
            1,
        ),
    ],
    ids=["update", "init", "double_disclosure"],
)
def test_slot_counts_below_what_a_cell_needs_are_refused(
    text: str, field: str, least: int
) -> None:
    assert _refusal(text) == (
        f"challenge.{field}: the grid's cells need {least} or more slots"
    )


def test_a_negative_slot_count_is_refused() -> None:
    with pytest.raises(BadConfig) as refused:
        replace(GOOD_CHALLENGE, init_slots=-1)

    assert str(refused.value) == "challenge.init_slots: needs 0 or more slots"


@pytest.mark.parametrize(
    "field", ["event_cue_weight", "coarse_cue_weight", "exact_cue_weight"]
)
@pytest.mark.parametrize("weight", ["-1", "-0.5", "nan", "inf"])
def test_a_cue_weight_off_zero_and_up_is_refused(
    field: str, weight: str
) -> None:
    assert _refusal(_document(**{field: weight})) == (
        f"challenge.{field}: needs a finite weight of 0 or more"
    )


@pytest.mark.parametrize("share", ["-0.1", "1.5", "nan", "inf"])
def test_an_exact_cue_share_off_zero_to_one_is_refused(share: str) -> None:
    assert _refusal(_document(exact_cue_share=share)) == (
        "challenge.exact_cue_share: needs a share from 0 to 1"
    )


def test_the_cue_weights_and_the_exact_share_load_as_floats() -> None:
    config = parse_config(
        _document(
            event_cue_weight="0",
            coarse_cue_weight="2.5",
            exact_cue_weight="1",
            exact_cue_share="1",
        )
    )

    weights = config.challenge.cue_weights
    assert weights == CueWeights(
        event=0.0, coarse=2.5, exact=1.0, exact_share=1.0
    )
    assert all(
        isinstance(number, float)
        for number in (
            weights.event,
            weights.coarse,
            weights.exact,
            weights.exact_share,
        )
    )


# A grid whose first levels are not each axis's smallest or first written,
# so a default taken another way shows.
NAMED_GRID = Grid(
    num_sessions=(4, 8),
    versions=(4, 1),
    mode=(Mode.DATED, Mode.LATEST),
    lures=(2, 0),
    status=(Status.ABSENT, Status.ANSWERABLE),
    hops=(1, 0),
    m=3,
)


# Every axis at its first level, as NAMED_GRID lists them.
FIRST_CELL = Cell(
    num_sessions=4,
    spec=ChallengeSpec(
        versions=4, mode=Mode.DATED, lures=2, status=Status.ABSENT, hops=1
    ),
)


def test_a_cell_named_by_nothing_is_at_every_axiss_first_level() -> None:
    assert NAMED_GRID.cell({}) == FIRST_CELL


def test_a_named_level_is_read_and_the_rest_take_their_first() -> None:
    cell = NAMED_GRID.cell({"num_sessions": "8", "mode": "latest", "hops": "0"})

    assert cell == Cell(
        num_sessions=8,
        spec=ChallengeSpec(
            versions=4,
            mode=Mode.LATEST,
            lures=2,
            status=Status.ABSENT,
            hops=0,
        ),
    )


def test_every_cell_is_named_by_its_levels_written() -> None:
    for cell in NAMED_GRID.cells():
        named = {axis: str(cell.level(axis)) for axis in CELL_AXES}

        assert NAMED_GRID.cell(named) == cell


def test_leading_zeros_name_the_same_level() -> None:
    cell = NAMED_GRID.cell({"num_sessions": "08", "lures": "00"})

    assert cell == Cell(
        num_sessions=8,
        spec=ChallengeSpec(
            versions=4, mode=Mode.DATED, lures=0, status=Status.ABSENT, hops=1
        ),
    )


# A caller's other names, such as a query's dir or index, are its own.
def test_a_name_that_is_no_axis_is_passed_over() -> None:
    assert NAMED_GRID.cell({"index": "x", "dir": ""}) == FIRST_CELL


@pytest.mark.parametrize(
    ("axis", "said", "levels", "message"),
    [
        ("num_sessions", "7", (4, 8), "4, 8: '7'"),
        ("versions", "3", (4, 1), "4, 1: '3'"),
        ("versions", "", (4, 1), "4, 1: ''"),
        (
            "mode",
            "sometime",
            (Mode.DATED, Mode.LATEST),
            "dated, latest: 'sometime'",
        ),
        (
            "mode",
            "LATEST",
            (Mode.DATED, Mode.LATEST),
            "dated, latest: 'LATEST'",
        ),
        ("lures", "one", (2, 0), "2, 0: 'one'"),
        (
            "status",
            "unknown",
            (Status.ABSENT, Status.ANSWERABLE),
            "absent, answerable: 'unknown'",
        ),
        ("hops", "2", (1, 0), "1, 0: '2'"),
        ("hops", "-1", (1, 0), "1, 0: '-1'"),
        ("hops", "+1", (1, 0), "1, 0: '+1'"),
        ("hops", " 1", (1, 0), "1, 0: ' 1'"),
    ],
)
def test_a_level_the_grid_does_not_hold_is_refused_with_its_levels(
    axis: str, said: str, levels: tuple[object, ...], message: str
) -> None:
    with pytest.raises(UnknownLevel) as refused:
        NAMED_GRID.cell({axis: said})

    assert (refused.value.axis, refused.value.said) == (axis, said)
    assert refused.value.levels == levels
    assert str(refused.value) == f"{axis} needs one of the levels {message}"


def test_the_levels_are_each_axiss_in_the_order_of_a_cells_axes() -> None:
    levels = NAMED_GRID.levels()

    assert tuple(levels) == CELL_AXES
    assert levels["mode"] == (Mode.DATED, Mode.LATEST)
    assert levels["num_sessions"] == (4, 8)
