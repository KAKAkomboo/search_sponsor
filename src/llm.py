"""Спільна обгортка над Claude API (ключ — у змінній середовища ANTHROPIC_API_KEY)."""
import os

MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")


def get_client():
    """Повертає anthropic.Anthropic() або None, якщо немає ключа/пакета."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        return anthropic.Anthropic()
    except ImportError:
        return None


def text_of(resp) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
