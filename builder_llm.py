"""The Builder model's system prompt: the rules for the CadQuery scripts it writes. Edit prompts/builder.md."""
import prompt_files

SYSTEM = prompt_files.get("builder", "system")
