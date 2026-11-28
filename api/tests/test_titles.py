import pytest
from pydantic import ValidationError

from app.llm.fake_provider import FakeProvider
from app.services.titles import ConversationMeta, generate_title


def test_meta_normalises_title_and_tags() -> None:
    meta = ConversationMeta(
        title='  "Debugging   Rust lifetimes."  ', tags=["Rust", "rust", "Memory Safety!", "a", "b", "c"]
    )
    assert meta.title == "Debugging Rust lifetimes"
    assert meta.tags == ["rust", "memory-safety", "a", "b"]


def test_meta_rejects_empty_title() -> None:
    with pytest.raises(ValidationError):
        ConversationMeta(title="  ...  ", tags=[])


async def test_generate_title_with_fake_provider() -> None:
    result = await generate_title(FakeProvider(), "Plan a trip to Kyoto in spring", "Sure!")
    assert result.value.title == "Plan a trip to Kyoto in"
    assert "kyoto" in result.value.tags
