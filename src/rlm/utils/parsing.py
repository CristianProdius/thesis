"""
Parsing utilities for RLM trajectories.
"""

import re
from typing import TYPE_CHECKING

from src.rlm.core.types import REPLResult, RLMIteration

if TYPE_CHECKING:
    from src.rlm.environments.base_env import BaseEnv


def find_code_blocks(text: str) -> list[str]:
    """
    Find REPL code blocks in text wrapped in triple backticks and return List of content(s).
    Returns None if no code blocks are found.
    """
    pattern = r"```repl\s*\n(.*?)\n```"
    results = []

    for match in re.finditer(pattern, text, re.DOTALL):
        code_content = match.group(1).strip()
        results.append(code_content)

    return results


def find_final_answer(text: str, environment: "BaseEnv | None" = None) -> str | None:
    """
    Find FINAL(...) or FINAL_VAR(...) statement in response and return the final answer string.

    If FINAL_VAR is found and an environment is provided, executes code to retrieve the variable value.
    Returns None if neither pattern is found.
    """
    # Try FINAL_VAR first - look for variable reference
    # More flexible pattern: doesn't require start of line, handles various formats
    final_var_patterns = [
        r'FINAL_VAR\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)',  # FINAL_VAR(varname)
        r'FINAL_VAR\(\s*["\']([a-zA-Z_][a-zA-Z0-9_]*)["\']\s*\)',  # FINAL_VAR("varname")
    ]

    for pattern in final_var_patterns:
        match = re.search(pattern, text)
        if match:
            variable_name = match.group(1).strip()
            if environment is not None:
                # Try to get the variable value directly from locals
                result = environment.execute_code(f"print({variable_name})")
                final_answer = result.stdout.strip()
                if final_answer and not final_answer.startswith("Error"):
                    return final_answer
                # Fallback: try FINAL_VAR function
                result = environment.execute_code(f"print(FINAL_VAR({variable_name!r}))")
                final_answer = result.stdout.strip()
                if final_answer and not final_answer.startswith("Error"):
                    return final_answer
            return None

    # Try FINAL() pattern - captures the literal answer
    # Handle multi-line content with balanced parentheses
    final_patterns = [
        r'FINAL\(\s*"([^"]+)"\s*\)',  # FINAL("answer")
        r"FINAL\(\s*'([^']+)'\s*\)",  # FINAL('answer')
        r'FINAL\(\s*([^)]+)\s*\)',    # FINAL(answer) - fallback
    ]

    for pattern in final_patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            answer = match.group(1).strip()
            # If it looks like a variable name and we have an environment, try to resolve it
            if environment is not None and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', answer):
                result = environment.execute_code(f"print({answer})")
                resolved = result.stdout.strip()
                if resolved and not resolved.startswith("Error") and "NameError" not in result.stderr:
                    return resolved
            # Strip quotes if present
            answer = answer.strip('"\'')
            return answer

    return None


def format_iteration(
    iteration: RLMIteration, max_character_length: int = 20000
) -> list[dict[str, str]]:
    """
    Format an RLM iteration (including all code blocks) to append to the message history for
    the prompt of the LM in the next iteration.
    """
    messages = [{"role": "assistant", "content": iteration.response}]

    for code_block in iteration.code_blocks:
        code = code_block.code
        result = code_block.result
        result = format_execution_result(result)
        if len(result) > max_character_length:
            result = (
                result[:max_character_length]
                + f"... + [{len(result) - max_character_length} chars...]"
            )

        execution_message = {
            "role": "user",
            "content": f"Code executed:\n```python\n{code}\n```\n\nREPL output:\n{result}",
        }
        messages.append(execution_message)
    return messages


def format_execution_result(result: REPLResult) -> str:
    """Format the execution result as a string for display."""
    result_parts = []

    if result.stdout:
        result_parts.append(f"\n{result.stdout}")

    if result.stderr:
        result_parts.append(f"\n{result.stderr}")

    important_vars = {}
    for key, value in result.locals.items():
        if not key.startswith("_") and key not in [
            "__builtins__",
            "__name__",
            "__doc__",
        ]:
            if isinstance(value, (str, int, float, bool, list, dict, tuple)):
                important_vars[key] = ""

    if important_vars:
        result_parts.append(f"REPL variables: {list(important_vars.keys())}\n")

    return "\n\n".join(result_parts) if result_parts else "No output"
