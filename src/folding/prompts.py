"""
Summary prompts for context folding.

Based on FoldAgent-main/agents/prompts.py
"""

SUMMARY_PROMPT_CODE = """The current context is full. Your task will be delegate to another agent. Now summarize all your progress, current status, and what need to do next. Make sure the summary is clear. You summary should track:

USER_CONTEXT: (Preserve essential user requirements, goals, and clarifications in concise form)

COMPLETED: (Tasks completed so far, with brief results)
PENDING: (Tasks that still need to be done)
CURRENT_STATE: (Current variables, data structures, or relevant state)

For code-specific tasks, also include:
CODE_STATE: {File paths, function signatures, data structures}
TESTS: {Failing cases, error messages, outputs}
CHANGES: {Code edits, variable updates}
DEPS: {Dependencies, imports, external calls}
VERSION_CONTROL_STATUS: {Repository state, current branch, PR status, commit history}

PRIORITIZE:
1. Adapt tracking format to match the actual task type
2. Capture key user requirements and goals
3. Distinguish between completed and pending tasks
4. Keep all sections concise and relevant

SKIP: Tracking irrelevant details for the current task type

Example formats:

For code tasks:
USER_CONTEXT: Fix FITS card float representation issue
COMPLETED: Modified mod_float() in card.py, all tests passing
PENDING: Create PR, update documentation
CODE_STATE: mod_float() in card.py updated
TESTS: test_format() passed

Now generate the summary, and put your summary inside tag
<summary>
</summary>"""

SUMMARY_PROMPT_SEARCH = '''Your operational context is full. Generate a concise handover summary by populating the template below. This summary will be your **sole context** for continuing this task. Be brief but ensure all critical data is present.

---

### **`// RESEARCH STATE HANDOVER //`**

**1. Mission Objective**
* **Original Query:** [State the user's verbatim query.]
* **Verification Checklist:**
    * `[Status]` [Checklist Item 1]
    * `[Status]` [Checklist Item 2]
    * ... (List all items with status: `[VERIFIED]`, `[PENDING]`, etc.)

**2. Key Findings**
* [List the most critical, verified facts with sources.]
    * **Fact:** ... **Sources:** [docid)
    * **Fact:** ... **Sources:** [docid)
* **Discrepancies:** [Note any conflicting information found between sources.]

**3. Tactical Plan**
* **Promising Leads:** [List the best remaining keywords, sources, or angles to investigate.]
* **Known Dead Ends:** [List queries or sources that proved useless to avoid repetition.]
* **Immediate Next Action:** [State the exact tool call or query you were about to execute next.]

Now generate the summary, and put your summary inside tag
<summary>
</summary>'''

SUMMARY_PROMPT_GENERAL = """The current context is full. Your task will be delegated to a continuation session. Generate a comprehensive summary of your progress that will serve as the sole context for continuing this work.

Your summary should include:

## Original Task
- The exact task/query you were asked to accomplish
- Key requirements and constraints

## Progress Made
- What has been completed
- Key findings or results
- Important decisions made

## Current State
- Where you stopped in the process
- Any intermediate results or data
- Variables or context that need to be preserved

## Next Steps
- What remains to be done
- Recommended approach for continuation
- Any blockers or challenges identified

Now generate the summary, and put your summary inside tag
<summary>
</summary>"""


def get_summary_prompt(workflow: str = "general") -> str:
    """Get the appropriate summary prompt for the workflow type."""
    prompts = {
        "code": SUMMARY_PROMPT_CODE,
        "search": SUMMARY_PROMPT_SEARCH,
        "general": SUMMARY_PROMPT_GENERAL,
    }
    return prompts.get(workflow, SUMMARY_PROMPT_GENERAL)
