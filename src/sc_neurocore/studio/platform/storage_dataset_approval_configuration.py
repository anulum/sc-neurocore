# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dataset approval inputs for the isolated worker

"""Select the read-only signed approval catalogue independently of project storage."""

import os
import stat
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

ROOT_ENV: Final = "SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT"
DIGEST_ENV: Final = "SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256"
_CATALOGUE_MAX_BYTES = 1 << 20


class DatasetApprovalWorkerConfiguration(BaseModel):
    """Pin the operator-selected approval catalogue used by dataset exports."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    root: Path
    catalogue_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def validate_root(self) -> Self:
        """Require an ordinary absolute catalogue directory."""
        if not self.root.is_absolute() or self.root.resolve(strict=True) != self.root:
            raise ValueError("The dataset approval directory must be absolute and canonical.")
        if not self.root.is_dir():
            raise ValueError("The dataset approval directory is unavailable.")
        return self

    def environment(self) -> dict[str, str]:
        """Give the fixed worker bootstrap only the catalogue path and digest."""
        return {ROOT_ENV: str(self.root), DIGEST_ENV: self.catalogue_sha256}

    def check_catalogue(self) -> None:
        """Confirm that the compute identity can open the exact pinned catalogue index."""
        descriptor = os.open(
            self.root / "catalogue.json",
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
        )
        try:
            file = os.fstat(descriptor)
            if not stat.S_ISREG(file.st_mode) or not 0 < file.st_size <= _CATALOGUE_MAX_BYTES:
                raise ValueError("The dataset approval index must be an ordinary bounded file.")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                raw = stream.read(_CATALOGUE_MAX_BYTES + 1)
            if len(raw) != file.st_size or sha256(raw).hexdigest() != self.catalogue_sha256:
                raise ValueError("The dataset approval index differs from its selected identity.")
        finally:
            os.close(descriptor)


def approval_from_environment(
    environment: Mapping[str, str],
) -> DatasetApprovalWorkerConfiguration:
    """Read the configured approval identity without consulting any job request."""
    return DatasetApprovalWorkerConfiguration(
        root=Path(environment[ROOT_ENV]),
        catalogue_sha256=environment[DIGEST_ENV],
    )
