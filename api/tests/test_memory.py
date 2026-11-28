from app.llm.base import Message
from app.llm.fake_provider import FakeProvider
from app.memory import message_tokens, plan_context, system_with_summary, update_summary


def _history(n: int, words: int = 40) -> list[Message]:
    return [
        Message(role="user" if i % 2 == 0 else "assistant", content=f"message {i} " + "lorem " * words)
        for i in range(n)
    ]


def test_everything_fits_within_budget() -> None:
    history = _history(4, words=5)
    plan = plan_context(history, summarized_count=0, budget_tokens=10_000, min_recent=2)
    assert plan.window == history
    assert plan.to_summarize == []
    assert plan.summarized_count == 0


def test_window_slides_and_older_messages_are_summarised() -> None:
    history = _history(21)  # ~65 tokens each
    plan = plan_context(history, summarized_count=0, budget_tokens=300, min_recent=2)
    assert plan.window_tokens <= 300
    assert plan.window[-1] is history[-1]
    assert plan.window[0].role == "user"
    assert plan.to_summarize == history[: len(history) - len(plan.window)]
    assert plan.summarized_count == len(plan.to_summarize)


def test_min_recent_is_kept_even_when_over_budget() -> None:
    history = _history(5, words=500)
    plan = plan_context(history, summarized_count=0, budget_tokens=10, min_recent=3)
    assert plan.window == history[2:]
    assert [m.role for m in plan.window] == ["user", "assistant", "user"]


def test_cut_point_only_moves_forward() -> None:
    history = _history(10, words=5)
    plan = plan_context(history, summarized_count=6, budget_tokens=10_000, min_recent=2)
    assert plan.window == history[6:]
    assert plan.summarized_count == 6


def test_images_count_toward_budget() -> None:
    from app.llm.base import ImagePart

    plain = Message(role="user", content="hi")
    with_image = Message(role="user", content="hi", images=[ImagePart("image/png", "AAAA")])
    assert message_tokens(with_image) - message_tokens(plain) >= 500


async def test_update_summary_uses_fast_model() -> None:
    summary, usage = await update_summary(FakeProvider(), "", _history(4, words=3))
    assert "user: message 0" in summary
    assert usage.input_tokens > 0
    assert "Summary of earlier conversation" in system_with_summary("SYS", summary)
    assert system_with_summary("SYS", "") == "SYS"
