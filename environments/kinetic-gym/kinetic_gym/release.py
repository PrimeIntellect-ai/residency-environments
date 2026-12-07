"""The published benchmark on Hugging Face: which frozen gate output serves each level.

A release is a dataset revision holding release.json and one flat folder per family, families/<family>/. Pinning the
revision pins every family's code, so results name exactly what they ran on.
"""

from pathlib import Path

from pydantic import Field

from .family import FamilyManifest, FamilySpec, Strict
from .qualify import directory_sha256

REPO = "semioz/kinetic-gym-tasks"
# The published benchmark, loaded when a config names no other task source.
REVISION = "f79b0252b402f9cd737a6ccfd63357b97d7e6a1b"


def runtime_file(path: str, module: str) -> bool:
    """What the sandbox loads: the family module and public/. Everything else in a candidate is the builder's tooling,
    including the reference controller and privileged oracles, so it stays with the owner."""
    return path.split("/", 1)[0] in (module, f"{module}.py", "public")


class ReleaseFamily(Strict):
    family: str = Field(pattern=r"^[a-z][a-z0-9-]{0,31}$")
    """Directory under families/ that holds all of this family's levels."""
    source: str
    """Gate output the published code was frozen as."""
    module: str
    """Package or module in the family folder that serves these levels. When a family's level ranges need different
    code (pinball's episode length, humanoid's action space), each range's package is named for its levels."""
    public: str = "public"
    """Folder in the family folder copied to the agent's workspace for these levels, if it exists."""
    manifest: FamilyManifest
    spec: FamilySpec
    candidate_sha256: str
    """Digest of the whole family folder, which holds only runtime files."""
    gate_candidate_sha256: str
    """Digest of the source snapshot as its gate measured it, for provenance."""
    levels: list[int] = Field(min_length=1)

    def candidate(self, root: Path) -> Path:
        path = root / "families" / self.family
        if directory_sha256(path) != self.candidate_sha256:
            raise ValueError(f"{path} differs from the published candidate {self.candidate_sha256}")
        return path


class Release(Strict):
    families: list[ReleaseFamily] = Field(min_length=1)


def download(revision: str, repo: str = REPO) -> tuple[Path, Release]:
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=["release.json", "families/**"])
    )
    return root, Release.model_validate_json((root / "release.json").read_text())
