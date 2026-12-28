"""The text sent to the translation model. Everything here is a pure function."""
import logging

import langcodes
from langcodes.tag_parser import LanguageTagError
from pysubs2 import SSAEvent, SSAFile

from baberu import constants
from baberu.providers.llm.base import Prompt

logger = logging.getLogger(__name__)

RETRY_MARKER = "Translate only these entries, keeping their numbers:\n\n"


def system_prompt(lang_from: str, lang_to: str, frames: bool = False) -> str:
    """Creates the system prompt for the LLM translator role. `frames` adds a line about video frames."""
    prompt: str = f"You are a professional translator from {_get_lang_name(lang_from)} to natural colloquial {_get_lang_name(lang_to)}. Translate the provided subtitle entries liberally and concisely, as subtitles to be read at a glance: prefer short wording, while preserving the meaning and nuance. Return ONLY the translated entries, each with its number, maintaining EXACT entry count and order. Do not merge entries.\n\nSpecial instructions:\n1. '{constants.CONTINUE_FLAG}' indicates that text was split mid-sentence to be continued on the next entries. You must omit '{constants.CONTINUE_FLAG}' from the translated text.\n2. As per ASS syntax, use the special escape character '\\N' for line breaks within a subtitle entry.\n3. Use ASS syntax for styling if needed (e.g. {{\\i1}}italics{{\\i0}}). \n4. Do not split {_get_lang_name(lang_to)} words across subtitle entries.\n5. Where the context gives a term as \"(Mis-spelled: X)\", any X in the source is that term misheard: always translate it as the correct term."
    if frames:
        prompt += "\n6. Frames from the video may follow the entries. Use them to understand who is speaking and what is happening."
    return prompt


def translate_prompt(previous_translations: list[str],
                     context_prompt: str,
                     current_batch: list[SSAEvent],
                     lang_from: str,
                     lang_to: str,
                     context_lines: int) -> str:
    """Constructs the user prompt for translating a batch of subtitles.

    `previous_translations` are earlier lines of this translation, never source lines.
    """
    return (f"{_preamble(previous_translations, context_prompt, context_lines)}"
            f"Translate the following {len(current_batch)} {_get_lang_name(lang_from)} subtitle entries to "
            f"{_get_lang_name(lang_to)}. Keep each entry's number. Maintain exact entry count and order:\n\n"
            f"{_entries(current_batch)}")


def targeted_retry_prompt(previous_translations: list[str],
                          context_prompt: str,
                          current_batch: list[SSAEvent],
                          accepted: dict[int, str],
                          needed: dict[int, str],
                          lang_from: str,
                          lang_to: str,
                          context_lines: int) -> str:
    """Asks again for only the entries that came back wrong. Keys are indexes in the batch.

    The whole batch and the translations already accepted are included.
    """
    return (f"{_preamble(previous_translations, context_prompt, context_lines)}"
            f"These are {len(current_batch)} {_get_lang_name(lang_from)} subtitle entries:\n\n"
            f"{_entries(current_batch)}"
            f"{still_needed(current_batch, accepted, needed, lang_to)}")


def still_needed(current_batch: list[SSAEvent],
                 accepted: dict[int, str],
                 needed: dict[int, str],
                 lang_to: str,
                 first: int = 1) -> str:
    """Follows a batch's entries, asking for only the ones that came back wrong.

    Keys are indexes in the batch, whose first entry is numbered `first`.
    """
    target_name = _get_lang_name(lang_to)
    accepted_text = "\n".join(f"{i + first}. {accepted[i]}" for i in sorted(accepted)) or "(none)"
    reasons = "; ".join(f"entry {i + first} was {reason}" for i, reason in sorted(needed.items()))
    wanted = sorted(needed)
    return (f"\n\nTheir {target_name} translations so far:\n\n{accepted_text}\n\n"
            f"Some entries are still needed ({reasons}). Translate each of them to {target_name} "
            f"so it fits the entries around it. Return one line per entry and nothing else. "
            f"{RETRY_MARKER}"
            f"{_entries([current_batch[i] for i in wanted], [i + first for i in wanted])}")


def conversation_opening(context_prompt: str, events: list[SSAEvent]) -> str:
    """Starts a translation done as one conversation: the notes, then every source entry, numbered from 1."""
    return (f"{context_section(context_prompt)}"
            f"This is the whole transcript, for reference:\n\n{_entries(events)}\n\n"
            f"It is translated in parts. In each request, translate only the entries it asks for, and keep names, "
            f"terms and tone consistent with your earlier translations.\n\n")


def conversation_request(previous_translations: list[str],
                         current_batch: list[SSAEvent],
                         first: int,
                         lang_from: str,
                         lang_to: str,
                         context_lines: int) -> str:
    """Asks for the next batch in a conversation. Its first entry is numbered `first`.

    `previous_translations` are earlier lines of this translation that the conversation doesn't hold.
    """
    numbers = list(range(first, first + len(current_batch)))
    return (f"{_recent(previous_translations, context_lines)}"
            f"Translate the following {len(current_batch)} {_get_lang_name(lang_from)} subtitle entries, "
            f"{numbers[0]} to {numbers[-1]}, to {_get_lang_name(lang_to)}. Keep each entry's number. "
            f"Maintain exact entry count and order:\n\n"
            f"{_entries(current_batch, numbers)}")


def conversation_reply(translations: dict[int, str]) -> str:
    """Accepted translations by entry number, as the model's reply in a conversation."""
    return "\n".join(f"{number}. {line}" for number, line in sorted(translations.items()))


def with_frames(prompt: str, frames: list, events: list[SSAEvent], numbers: list[int] | None = None) -> Prompt:
    """Adds video frames after a prompt, each marked with its time and the entries it shows.

    `frames` are frames.Frame. `numbers` are the numbers `events` have in the prompt,
    1, 2, ... by default. With no frames, returns `prompt` as it is.
    """
    if not frames:
        return prompt
    numbers = numbers or list(range(1, len(events) + 1))
    parts: list = [prompt, "\n\nFrames from the video, each marked with the entries it shows:"]
    for frame in frames:
        shown = [number for number, event in zip(numbers, events) if frame.scene.overlaps(event)]
        parts += [f"\nFrame {_clock(frame.scene.start_ms)}-{_clock(frame.scene.end_ms)}, {_entry_label(shown)}:",
                  frame.image]
    return parts


def _clock(ms: int) -> str:
    """A time as m:ss, or h:mm:ss from one hour on."""
    hours, rest = divmod(ms // 1000, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _entry_label(numbers: list[int]) -> str:
    """'entry 4', 'entries 4-6' or 'entries 2, 4-6'; 'no entries' for none."""
    if not numbers:
        return "no entries"
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    text = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in runs)
    return f"entry {text}" if len(numbers) == 1 else f"entries {text}"


def context_section(context_prompt: str) -> str:
    """How every translation prompt starts. It is the same for every batch."""
    return f"Context:\n{context_prompt}\n\n"


def _preamble(previous_translations: list[str], context_prompt: str, context_lines: int) -> str:
    return context_section(context_prompt) + _recent(previous_translations, context_lines)


def _recent(previous_translations: list[str], context_lines: int) -> str:
    """The last translated entries, or nothing when there are none."""
    recent = previous_translations[-context_lines:] if context_lines > 0 else []
    if not recent:
        return ""
    return (f"For continuity, here are the last {len(recent)} translated entries:\n"
            + "\n".join(recent) + "\n\n\nContinue directly from the last entry. ")


def _entries(events: list[SSAEvent], numbers: list[int] | None = None) -> str:
    """Numbers subtitle entries for a prompt, one per line."""
    numbers = numbers or list(range(1, len(events) + 1))
    return "\n".join(f"{number}. {_one_line(event.text)}" for number, event in zip(numbers, events))


def _one_line(text: str) -> str:
    """Sends every line break, real or ASS soft '\\n', as the ASS hard break '\\N'."""
    return text.replace("\r\n", "\n").replace("\n", "\\N").replace("\\n", "\\N")


def context_prompt(subtitles: SSAFile, filename: str, lang_from: str, lang_to: str, details: str = "") -> str:
    """Constructs the prompt for generating a context summary from subtitles.

    `details` is what is known about the video besides its transcript, such as its
    title, description and the keyterms given to the transcription service.
    """
    sub_events: str = "\n".join(i.text.replace(constants.CONTINUE_FLAG, "") for i in subtitles.events)
    if details:
        filename = f"{filename}\n{details}\n\nTranscript:"

    prompt: str = f"You are commissioning a translator and they have requested information in English. They will be provided with only the transcript attached. They will not be provided the source audio or video or other material. Make no reference to those. You are to: (1) State whether the transcript is high quality or if it was auto-generated with errors to inform the translator how strictly or liberally to follow the text, (2) State what the content is in 1 sentence, (3) Summarize the contents in 4 sentences, and (4) Under the header 'Glossary', provide a comprehensive simple mapping of jargon, names and titles from {_get_lang_name(lang_from)} to {_get_lang_name(lang_to)} for the translator to keep consistent, noting mis-spellings if any.\nGlossary Format:\n'Correct {_get_lang_name(lang_from)}: {_get_lang_name(lang_to)} (Mis-spellings: Mis-spelled {_get_lang_name(lang_from)})')\nみりにゃ: Mirinya, nickname of Otani Emiri (Mis-spelled: みーにゃん)\n\nRespond in text format with no special formatting or numbering. Provide only the information requested. Be concise. Japanese names should be lastname-firstname order. Search the internet to ensure accuracy of the glossary.\n\nTranscript of Video: {filename}\n{sub_events}"

    return prompt


def language_name(bcp47_code: str) -> str:
    """The English name of a language, e.g. Japanese for ja."""
    return _get_lang_name(bcp47_code)


def _get_lang_name(bcp47_code: str) -> str:
  """Gets the English display name for a BCP 47 language code."""
  try:
    lang = langcodes.Language.get(bcp47_code)
    return lang.display_name('en')
  except (LookupError, LanguageTagError):
    logger.warning(f"Language code {bcp47_code} could not be parsed.")
    return bcp47_code
