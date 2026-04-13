from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class TlsPhaseDef:
    """
    A single phase from a SUMO traffic light program definition.
    """

    index: int
    duration: float
    state: str


@dataclass(frozen=True)
class TlsProgramDef:
    """
    A complete TLS program as reported by TraCI.

    This project intentionally does NOT construct custom phase strings in Python.
    Instead, it reads the program generated/defined by SUMO and switches by phase index.
    """

    program_id: str
    phases: List[TlsPhaseDef]


def read_tls_program(traci, tls_id: str, *, program_id: Optional[str] = None) -> TlsProgramDef:
    """
    Read the traffic light program using:
      traci.trafficlight.getCompleteRedYellowGreenDefinition()

    If program_id is not provided, the currently active program is used.
    """
    defs = list(traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id))
    if not defs:
        raise RuntimeError(f"No TLS definitions found for '{tls_id}'.")

    current_program_id = traci.trafficlight.getProgram(tls_id)
    target_id = program_id or current_program_id

    logic = next((d for d in defs if getattr(d, "programID", None) == target_id), None) or defs[0]
    phases = getattr(logic, "phases", None)
    if not phases:
        raise RuntimeError(f"No phases found for TLS '{tls_id}' program '{getattr(logic, 'programID', None)}'.")

    out: List[TlsPhaseDef] = []
    for idx, p in enumerate(phases):
        out.append(TlsPhaseDef(index=int(idx), duration=float(getattr(p, "duration", 0.0)), state=str(getattr(p, "state", ""))))

    return TlsProgramDef(program_id=str(getattr(logic, "programID", target_id)), phases=out)


def candidate_green_phase_indices(phases: Sequence[TlsPhaseDef]) -> List[int]:
    """
    Heuristic: treat phases containing green (G/g) but not yellow (y/Y) as "candidate greens".
    """
    indices: List[int] = []
    for p in phases:
        if ("G" not in p.state) and ("g" not in p.state):
            continue
        if ("y" in p.state) or ("Y" in p.state):
            continue
        indices.append(int(p.index))
    return indices
