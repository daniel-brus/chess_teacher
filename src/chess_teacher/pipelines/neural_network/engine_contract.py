"""Training-batch versions the laptop and the caller can both name.

Health advertises every version in ``SUPPORTED_CONTRACTS``. The caller sends the
newest version both sides list. A release that does not change one of these
versions does not require a laptop image pull.

When a layout changes, append the new version and keep the old reader until
every caller has moved. Do not replace the tuple with only the new number.
``board_tensor`` must keep including ``BOARD_TENSOR_VERSION``.
"""

from __future__ import annotations

from chess_teacher.pipelines.neural_network.board_tensor import BOARD_TENSOR_VERSION
from chess_teacher.utils.engine_worker.errors import EngineBuildMismatchError

# Bump when assemble_state_vector order or meaning changes, and keep the old number.
STATE_CONTRACT = 1
# Bump when pack_candidate_tensors layout changes, and keep the old number.
CANDIDATE_CONTRACT = 1
# Bump when the JSON row schema or batch encoding changes, and keep a reader
# for the old encoding. Version 2 is the same JSON, gzip-compressed.
BATCH_CONTRACT = 2

SUPPORTED_CONTRACTS: dict[str, tuple[int, ...]] = {
    "batch": (1, BATCH_CONTRACT),
    "state": (STATE_CONTRACT,),
    "board_tensor": (BOARD_TENSOR_VERSION,),
    "candidate": (CANDIDATE_CONTRACT,),
}

_CONTRACT_KEYS = tuple(SUPPORTED_CONTRACTS)


def advertised_contracts() -> dict[str, list[int]]:
    return {key: list(versions) for key, versions in SUPPORTED_CONTRACTS.items()}


def choose_contract(remote: object) -> dict[str, int] | None:
    """Newest shared versions, or None when the laptop predates this contract.

    A present ``contracts`` object with no overlap is a refusal. Absence means
    the laptop still expects a pickle and a matching build id.
    """
    if remote is None:
        return None
    if not isinstance(remote, dict):
        raise EngineBuildMismatchError("engine worker contracts must be an object")
    chosen: dict[str, int] = {}
    for key in _CONTRACT_KEYS:
        remote_versions = _version_list(remote.get(key), key)
        common = sorted(set(SUPPORTED_CONTRACTS[key]) & set(remote_versions))
        if not common:
            raise EngineBuildMismatchError(
                f"no shared {key} contract local={list(SUPPORTED_CONTRACTS[key])} "
                f"remote={remote_versions}"
            )
        chosen[key] = common[-1]
    return chosen


def _version_list(value: object, key: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise EngineBuildMismatchError(f"engine worker {key} contract is missing")
    versions: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise EngineBuildMismatchError(f"engine worker {key} contract is not an integer list")
        versions.append(item)
    return versions
