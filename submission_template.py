"""Your submission for Challenge 2: automatic alignment.

Define align(tem, task). The scorer calls it once per episode, with the microscope already misaligned.
  tem   the microscope (see CHALLENGE.md for what it allows): set(), aberrations(), acquire(), analyze(),
        command(), state(), step(). score(), reveal() and challenge() are not available.
  task  {"id": "tem-focus-stig" or "corrector-ronch", "target": {...}, "task": "<the brief>", "budget": N}
Return when you are done; the true optics at that moment are scored. Every acquire() or analyze() counts
against the budget; running out ends the episode where it stands.
"""


def align(tem, task):
    if task["id"] == "tem-focus-stig":
        pass  # bring the objective to Scherzer focus (task["target"]["df_true_nm"]) with no astigmatism
    elif task["id"] == "corrector-ronch":
        pass  # make the Ronchigram's flat center as large and round as possible
