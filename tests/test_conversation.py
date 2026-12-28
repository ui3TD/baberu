"""Translating as one cached conversation, with models that can continue one."""
from types import SimpleNamespace

import pytest

from baberu.providers.llm import openrouter
from baberu.providers.llm.base import REFUSED, TRUNCATED, Completion, Conversation, Image, responses_usage
from baberu.providers.llm.openrouter import OpenRouterProvider
from baberu.settings import TranslationSettings
from baberu.subtitling import frames, sub_translation
from baberu.subtitling.frames import Scene
from baberu.subtitling.types import LineRange
from conftest import FakeLLM, is_retry, numbered_entries, numbered_subs, translate_all

MARKER = {"type": "ephemeral"}


def talker(responder=translate_all, **options) -> FakeLLM:
    return FakeLLM(responder, conversations=True, **options)


def run(tmp_path, llm, lines=6, fallback=None, line_range=None, source=None, **options):
    settings = TranslationSettings(**{"batch_lines": 2, **options})
    return sub_translation.translate(numbered_subs(lines), tmp_path / "partial.txt", "ctx", llm, fallback, "ja", "en",
                                     settings, line_range=line_range, frames=source)


def conversation(llm, call) -> Conversation:
    return llm.kwargs[call]["conversation"]


def sent(llm, call) -> list[dict]:
    """The messages OpenRouter would be sent for this call."""
    return OpenRouterProvider.messages(llm.calls[call], "sys", "", **llm.kwargs[call])


def flat(messages: list[dict]) -> list[tuple[str, str]]:
    """Every text in order with its role, without cache markers."""
    return [(m["role"], part if isinstance(part, str) else part.get("text", "[image]"))
            for m in messages for part in ([m["content"]] if isinstance(m["content"], str) else m["content"])]


def cached_part(messages: list[dict]) -> list[tuple[str, str]]:
    """The texts up to and including the last cache marker."""
    marked = [isinstance(part, dict) and "cache_control" in part
              for m in messages for part in ([m["content"]] if isinstance(m["content"], str) else m["content"])]
    return flat(messages)[:len(marked) - marked[::-1].index(True)]


def test_each_batch_sees_the_transcript_and_every_earlier_batch(tmp_path):
    llm = talker()

    result, _ = run(tmp_path, llm)

    assert result == [f"T:line{i}" for i in range(6)]
    assert [numbered_entries(call) for call in llm.calls] == [
        [(1, "line0"), (2, "line1")], [(3, "line2"), (4, "line3")], [(5, "line4"), (6, "line5")]]
    last = conversation(llm, 2)
    assert "ctx" in last.opening and "6. line5" in last.opening
    assert [e.request for e in last.exchanges] == llm.calls[:2]
    assert [e.reply for e in last.exchanges] == ["1. T:line0\n2. T:line1", "3. T:line2\n4. T:line3"]


def test_each_request_starts_with_what_the_last_one_cached(tmp_path):
    llm = talker()
    run(tmp_path, llm)

    for call in (1, 2):
        before = cached_part(sent(llm, call - 1))
        assert flat(sent(llm, call))[:len(before)] == before
        assert len(cached_part(sent(llm, call))) > len(before)


def test_frames_are_sent_after_the_marker_and_never_again(tmp_path, monkeypatch):
    def grab(video, seconds, height, output):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"jpeg")

    monkeypatch.setattr("baberu.tools.av_utils.grab_frame", grab)
    scenes = [Scene(i * 2000, i * 2000 + 2000) for i in range(6)]
    source = frames.FrameSource(tmp_path / "v.mp4", scenes, tmp_path / "frames", 480, 100)
    llm = talker(images=True)

    run(tmp_path, llm, source=source)

    for call in range(3):
        messages = sent(llm, call)
        assert sum(text == "[image]" for _, text in flat(messages)) == 2
        assert "[image]" not in [text for _, text in cached_part(messages)]
    assert "\nFrame 0:04-0:06, entry 3:" in llm.calls[1]


def test_a_retry_reuses_the_request_and_stays_out_of_the_history(tmp_path):
    def skips_line_1(prompt):
        entries = numbered_entries(prompt)
        return "\n".join(f"{n}. T:{t}" for n, t in entries if is_retry(prompt) or t != "line1")

    llm = talker(skips_line_1)
    result, _ = run(tmp_path, llm, lines=4)

    first, retry, second = llm.calls
    assert retry.startswith(first) and llm.kwargs[1]["cache_prefix"] == first
    assert numbered_entries(retry) == [(2, "line1")] and "1. T:line0" in retry
    assert cached_part(sent(llm, 1)) == cached_part(sent(llm, 0))
    assert [(e.request, e.reply) for e in conversation(llm, 2).exchanges] == [(first, "1. T:line0\n2. T:line1")]
    assert result == [f"T:line{i}" for i in range(4)]


def test_a_retry_uses_the_files_line_numbers(tmp_path):
    def skips_line_3(prompt):
        entries = numbered_entries(prompt)
        return "\n".join(f"{n}. T:{t}" for n, t in entries if is_retry(prompt) or t != "line3")

    llm = talker(skips_line_3)
    result, _ = run(tmp_path, llm, lines=4)

    assert numbered_entries(llm.calls[2]) == [(4, "line3")] and "entry 4 was missing" in llm.calls[2]
    assert result == [f"T:line{i}" for i in range(4)]


def test_a_split_batch_is_one_exchange(tmp_path):
    def truncates_four(prompt):
        return Completion("", TRUNCATED) if len(numbered_entries(prompt)) > 2 else translate_all(prompt)

    llm = talker(truncates_four)
    result, _ = run(tmp_path, llm, lines=6, batch_lines=4)

    whole, half1, half2, after = llm.calls
    assert [n for n, _ in numbered_entries(half2)] == [3, 4]
    assert [e.request for e in conversation(llm, 2).exchanges] == [half1]
    assert [(e.request, e.reply) for e in conversation(llm, 3).exchanges] == [
        (whole, "1. T:line0\n2. T:line1\n3. T:line2\n4. T:line3")]
    assert result == [f"T:line{i}" for i in range(6)]


def test_a_resumed_run_sends_the_last_lines_and_builds_up_again(tmp_path):
    (tmp_path / "partial.txt").write_text("old0\nold1", encoding="utf-8")
    llm = talker()

    result, _ = run(tmp_path, llm, context_lines=1)

    assert conversation(llm, 0).exchanges == ()
    assert "last 1 translated entries:\nold1\n" in llm.calls[0] and "old0" not in llm.calls[0]
    assert [e.request for e in conversation(llm, 1).exchanges] == [llm.calls[0]]
    assert "translated entries:" not in llm.calls[1]
    assert result == ["old0", "old1", "T:line2", "T:line3", "T:line4", "T:line5"]


def test_a_range_uses_the_files_line_numbers(tmp_path):
    llm = talker()

    result, _ = run(tmp_path, llm, line_range=LineRange(3, 4))

    assert numbered_entries(llm.calls[0]) == [(4, "line3"), (5, "line4")]
    assert "translated entries:" not in llm.calls[0]
    assert result == ["line0", "line1", "line2", "T:line3", "T:line4"]


def test_the_fallback_gets_a_whole_prompt(tmp_path):
    llm = talker(lambda p: Completion("", REFUSED) if "line2" in p else translate_all(p))
    backup = talker(model="backup")

    result, _ = run(tmp_path, llm, fallback=backup)

    assert "conversation" not in backup.kwargs[0]
    assert "ctx" in backup.calls[0] and "T:line1" in backup.calls[0]
    assert numbered_entries(backup.calls[0]) == [(1, "line2"), (2, "line3")]
    assert conversation(llm, 2).exchanges[1].reply == "3. T:line2\n4. T:line3"
    assert result == [f"T:line{i}" for i in range(6)]


def test_lines_left_missing_are_not_in_the_history(tmp_path):
    llm = talker(lambda p: "\n".join(f"{n}. T:{t}" for n, t in numbered_entries(p) if t != "line1"))

    result, _ = run(tmp_path, llm, lines=4)

    assert result[1] == sub_translation.PLACEHOLDER
    assert conversation(llm, -1).exchanges[0].reply == "1. T:line0"


@pytest.mark.parametrize("llm,options", [
    (talker(), {"full_history": False}),
    (talker(context=80_000), {}),
    (FakeLLM(translate_all), {}),
])
def test_otherwise_each_batch_is_its_own_prompt(tmp_path, llm, options):
    run(tmp_path, llm, **options)

    assert all("conversation" not in kwargs for kwargs in llm.kwargs)
    assert "translated entries:\nT:line0\nT:line1\n" in llm.calls[1]


# --- OpenRouter ---

def test_openrouter_sends_two_markers_and_a_session():
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", refusal=None),
                                                     finish_reason="stop")], usage=None)
    calls = []
    provider = OpenRouterProvider("k", "anthropic/claude-opus-5.5", system_prompt="sys")
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: calls.append(kw) or reply)))
    talk = Conversation("notes").then("r1", "a1").then("r2", "a2")

    provider.complete(["r3", "Frame:", Image(b"jpg")], cache_prefix="r3", conversation=talk)
    provider.complete("again")

    assert calls[0]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "notes", "cache_control": MARKER},
                                     {"type": "text", "text": "r1"}]},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": [{"type": "text", "text": "r2"}]},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": [{"type": "text", "text": "r3", "cache_control": MARKER},
                                     {"type": "text", "text": "Frame:"},
                                     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,anBn"}}]},
    ]
    sessions = [call["extra_body"]["session_id"] for call in calls]
    assert sessions[0] and sessions[0] == sessions[1]


def test_only_claude_models_take_conversations():
    assert OpenRouterProvider("k", "anthropic/claude-opus-5.5").takes_conversation()
    other = OpenRouterProvider("k", "xiaomi/mimo-v2.6-pro")
    assert not other.takes_conversation()
    with pytest.raises(ValueError, match="conversations"):
        other.complete("hi", conversation=Conversation("notes"))


def test_the_context_length_comes_from_the_model_list(monkeypatch):
    monkeypatch.setattr(openrouter, "model_list", lambda: {"anthropic/a": {"context_length": 200_000}})

    assert OpenRouterProvider("k", "anthropic/a").context_tokens() == 200_000
    assert OpenRouterProvider("k", "anthropic/b").context_tokens() is None


def test_cache_writes_are_read_from_the_usage():
    usage = {"prompt_tokens": 9, "completion_tokens": 1,
             "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 3}}

    read = responses_usage("m", SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: usage)))

    assert (read.cached_tokens, read.cache_write_tokens) == (5, 3)
