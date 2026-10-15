"""Reproduce retained priority after cancelling a face task; memory only.
Assertions capture the current defect, not desired behavior after a fix.
"""
import sys
from pathlib import Path
import json
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unified_runtime.interaction_context import InteractionContext
context = InteractionContext()
observations = []
for at_ms, command in [
    (1000, {"action": "track_face", "target": "face", "priority": 90}),
    (1010, {"action": "clear_tracking", "target": "face"}),
    (1020, {"action": "track_object", "target": "object", "priority": 70}),
]:
    decision = context.prepare_command(command, at_ms=at_ms)
    if decision.accepted:
        context.commit_command(decision)
    observations.append({"command": command, "accepted": decision.accepted,
        "reason": decision.reason, "mode": context.mode,
        "retained_priority": context._gate.priority})
assert observations[1]["mode"] == "idle" and observations[1]["retained_priority"] == 90
assert not observations[2]["accepted"] and observations[2]["reason"] == "lower_priority"
print(json.dumps({"assertions_passed": True, "observations": observations}, ensure_ascii=False, indent=2))
