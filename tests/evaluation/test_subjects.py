from mbench.core.answer_schema import AskedRelation
from mbench.core.llm_client.client import (
    LlmRequest,
    Message,
    ResponseSchema,
    Role,
)
from mbench.evaluation.conditions import Preface
from mbench.evaluation.evaluation_config import CallPath, SubjectSettings
from mbench.evaluation.subjects import (
    LongContextSubject,
    answer_response_schema,
)
from mbench.packs.spec import LoadedPack
from tests.core.llm_client.fake_client import FakeClient, answered, echo

SETTINGS = SubjectSettings(
    name="small-1",
    model="maker/small-1",
    provider="maker",
    card={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    sampling={"temperature": 0.6, "top_p": 0.95},
    path=CallPath.SYNC,
    request_bytes=400_000,
    input_price=0.05,
    output_price=0.16,
)

SCHEMA = ResponseSchema(name="answer", schema={"type": "object"})


def test_an_answer_is_one_user_message_under_the_subject_s_settings() -> None:
    client = FakeClient(echo)
    reading = LongContextSubject(SETTINGS).open_reading(
        Preface("Read the history.", "\n\n")
    )

    reading.ingest("talk 0")
    reading.ingest("talk 1\nmore")
    reading.answer("When was it?", "Answer in JSON.", SCHEMA, client)

    # The card's `top_k` is only recorded: the sent values go out.
    assert client.calls == [
        LlmRequest(
            model="maker/small-1",
            provider="maker",
            messages=(
                Message(
                    Role.USER,
                    "Read the history.\n\n"
                    "talk 0\n\ntalk 1\nmore\n\n"
                    "When was it?\n\nAnswer in JSON.",
                ),
            ),
            sampling={"temperature": 0.6, "top_p": 0.95},
            response_schema=SCHEMA,
        )
    ]


def test_an_output_that_is_no_json_comes_back_as_it_is_from_one_call() -> None:
    client = FakeClient(lambda request: answered("I am not sure, sorry."))
    reading = LongContextSubject(SETTINGS).open_reading(None)

    response = reading.answer("When was it?", "Answer in JSON.", SCHEMA, client)

    assert response == answered("I am not sure, sorry.")
    assert len(client.calls) == 1


def test_a_reading_s_request_is_the_one_its_answer_sends() -> None:
    client = FakeClient(echo)
    reading = LongContextSubject(SETTINGS).open_reading(
        Preface("Read the history.", "\n")
    )
    reading.ingest("talk 0")

    request = reading.request("When was it?", "Answer in JSON.", SCHEMA)
    reading.answer("When was it?", "Answer in JSON.", SCHEMA, client)

    assert client.calls == [request]


def test_the_response_schema_is_the_answer_schema_of_the_asked_relation(
    pack: LoadedPack,
) -> None:
    asked = AskedRelation("DEPOSIT_ACCOUNT", "hasInterestRate")

    assert answer_response_schema(pack, asked) == ResponseSchema(
        name="answer",
        schema={
            "type": "object",
            "properties": {
                "answer": {
                    "anyOf": [
                        {"type": "number"},
                        {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 1,
                        },
                        {"type": "null"},
                    ]
                },
                "sessions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "The ids of the conversations the answer comes from,"
                        " each written exactly as the history writes it, as"
                        ' in "S-03".'
                    ),
                },
            },
            "required": ["answer", "sessions"],
            "additionalProperties": False,
        },
    )
