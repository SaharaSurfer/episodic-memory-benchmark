from mbench.challenge.cue import (
    CueFallback,
    CueForm,
    FallbackReason,
    cue_fallbacks,
    cue_forms,
)
from mbench.core.folds.graph import Pair
from mbench.core.records.ids import NodeId
from tests.challenge.disclosed import Disclosed
from tests.challenge.writer import PACK
from tests.packs.base.pack import (
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNT_CODE,
)
from tests.packs.base.values import (
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    OBSERVING,
    SMALL,
)

ASKED = "asked"
OTHER = "other"


def _fallbacks(
    disclosed: Disclosed, asked: frozenset[NodeId], pair: Pair, drawn: CueForm
) -> tuple[CueFallback, ...]:
    """The forms a cue drawn in that form passed over, naming the asked."""

    nodes = frozenset(disclosed.node(node) for node in asked)
    graph = disclosed.graph
    cues = cue_forms(disclosed.log, graph, PACK, pair, nodes, frozenset())
    assert drawn in {cue.form for cue in cues}

    return cue_fallbacks(cues, drawn, graph, PACK, pair, nodes)


def _alone_in_session_1() -> tuple[Disclosed, NodeId, NodeId]:
    """The asked telescope installed alone in session 1, another in 2.

    Both sessions share a month. Return its condition's node and its
    magnification's.
    """

    disclosed = Disclosed()
    condition = disclosed.say(1, ASKED, CONDITION, OBSERVING)
    magnification = disclosed.say(1, ASKED, MAGNIFICATION, LOW)
    disclosed.say(2, OTHER, CONDITION, OBSERVING)

    return disclosed, condition, magnification


def test_an_exact_cue_on_a_status_logs_each_form_above_it_with_its_reason() -> (
    None
):
    disclosed, condition, _ = _alone_in_session_1()

    fallbacks = _fallbacks(
        disclosed,
        frozenset({condition}),
        (NodeId(ASKED), CONDITION),
        CueForm.EXACT,
    )

    # Its own INIT would say the status; nothing else happened then; the
    # next session shares its month.
    assert fallbacks == (
        CueFallback(CueForm.EVENT_OWN, FallbackReason.STATUS_PAIR),
        CueFallback(CueForm.EVENT_OTHER, FallbackReason.NO_OTHER_EVENT),
        CueFallback(CueForm.COARSE, FallbackReason.MONTH_SHARED),
    )


def test_an_exact_cue_on_a_once_relation_logs_its_own_event_as_once() -> None:
    disclosed, _, _ = _alone_in_session_1()
    mirror = disclosed.say(1, ASKED, MIRROR_SIZE, SMALL)

    (own, *_) = _fallbacks(
        disclosed,
        frozenset({mirror}),
        (NodeId(ASKED), MIRROR_SIZE),
        CueForm.EXACT,
    )

    # Its INIT is unique, but a mirror size is set only when the telescope
    # is installed, so "its mirror size when it was installed" reads oddly.
    assert own == CueFallback(CueForm.EVENT_OWN, FallbackReason.ONCE_RELATION)


def test_an_event_drawn_passes_over_nothing() -> None:
    disclosed, _, magnification = _alone_in_session_1()

    fallbacks = _fallbacks(
        disclosed,
        frozenset({magnification}),
        (NodeId(ASKED), MAGNIFICATION),
        CueForm.EVENT_OWN,
    )

    assert fallbacks == ()


def test_a_kind_with_some_form_left_is_no_fallback() -> None:
    disclosed, condition, _ = _alone_in_session_1()
    # Another telescope installed beside the asked one, named by its mount
    # code, is an event of its session, and the event kind has a form.
    disclosed.say(1, OTHER + "-1", MOUNT_CODE, NORTH)
    disclosed.say(1, OTHER + "-1", CONDITION, OBSERVING)

    fallbacks = _fallbacks(
        disclosed,
        frozenset({condition}),
        (NodeId(ASKED), CONDITION),
        CueForm.EXACT,
    )

    # The exact date was the draw's to take, past the event; only the coarse
    # form was missing.
    assert fallbacks == (
        CueFallback(CueForm.COARSE, FallbackReason.MONTH_SHARED),
    )


def test_an_own_write_not_unique_and_a_conflicts_halves_have_reasons() -> None:
    disclosed = Disclosed()
    disclosed.say(1, ASKED, MAGNIFICATION, LOW)
    disclosed.say(2, ASKED, MAGNIFICATION, HIGH)
    third = disclosed.say(3, ASKED, MAGNIFICATION, EXTREME)
    halves = frozenset(
        {
            disclosed.say(4, ASKED, MAGNIFICATION, LOW),
            disclosed.say(4, ASKED, MAGNIFICATION, HIGH),
        }
    )
    pair = (NodeId(ASKED), MAGNIFICATION)

    # The third value is the pair's second update, which the graph can't
    # tell from its first.
    (own, *_) = _fallbacks(disclosed, frozenset({third}), pair, CueForm.EXACT)
    (contested, *_) = _fallbacks(disclosed, halves, pair, CueForm.EXACT)

    assert own == CueFallback(
        CueForm.EVENT_OWN, FallbackReason.OWN_WRITE_NOT_UNIQUE
    )
    assert contested == CueFallback(CueForm.EVENT_OWN, FallbackReason.CONTESTED)
