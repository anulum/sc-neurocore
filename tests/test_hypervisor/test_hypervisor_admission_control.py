# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAdmissionControl from former test_hypervisor.py

"""Focused suite: TestAdmissionControl from former test_hypervisor.py."""

from __future__ import annotations

from hypervisor_support import (
    _region,
    _tenant,
)
from sc_neurocore.hypervisor.hypervisor import (
    admission_check,
)


class TestAdmissionControl:
    """Admission of tenants against free capacity."""

    def test_admit_ok(self) -> None:
        """A tenant that fits is admitted."""
        t = _tenant("new")
        t.qos.max_neurons = 512
        regions = {0: _region(0, neurons=1024)}
        ok, msg = admission_check(t, regions, {})
        assert ok is True

    def test_reject_insufficient(self) -> None:
        """A tenant beyond the free capacity is refused as insufficient."""
        t = _tenant("new")
        t.qos.max_neurons = 2048
        regions = {0: _region(0, neurons=512)}
        ok, msg = admission_check(t, regions, {})
        assert ok is False
        assert "insufficient" in msg

    def test_reject_no_single_region_large_enough(self) -> None:
        """A tenant no single region can hold is refused."""
        # Aggregate free capacity is sufficient, but no single region can hold
        # the tenant: admission is refused because a tenant cannot be split.
        t = _tenant("new")
        t.qos.max_neurons = 800
        regions = {
            0: _region(0, neurons=512, base=0x4000_0000),
            1: _region(1, neurons=512, base=0x5000_0000),
        }
        ok, msg = admission_check(t, regions, {})
        assert ok is False
        assert msg == "no_single_region_large_enough"

    def test_reject_region_without_the_synapses(self) -> None:
        """A region with the neurons but not the synapses would not be allocated either."""
        t = _tenant("new")
        t.qos.max_synapses = 20_000
        small, large = _region(0), _region(1, base=0x5000_0000)
        small.num_synapses, large.num_synapses = 16_384, 20_000
        assert admission_check(t, {0: small}, {}) == (False, "no_single_region_large_enough")
        assert admission_check(t, {0: small, 1: large}, {}) == (True, "admitted")

    def test_reject_an_id_in_use(self) -> None:
        """A second tenant of the same id cannot be registered."""
        regions = {0: _region(0)}
        answer = admission_check(_tenant("a"), regions, {"a": _tenant("a")})
        assert answer == (False, "tenant_id_in_use")

    def test_least_shares_stay_within_the_whole(self) -> None:
        """Ten tenants with a tenth each fill the schedule, and the next one is refused."""
        regions = {0: _region(0)}
        held = {name: _tenant(name) for name in "abcdefghij"}
        for number, tenant in enumerate(held.values(), start=1):
            tenant.region_id = number
        refused, reason = admission_check(_tenant("k"), regions, held)
        assert (refused, reason) == (False, "insufficient_compute_share: need=0.1")
        del held["a"]
        assert admission_check(_tenant("k"), regions, held) == (True, "admitted")

    def test_a_region_is_kept_for_a_tenant_that_waits(self) -> None:
        """Two regions serve one that waits and one that asks, whichever needs the larger one."""
        regions = {0: _region(0, neurons=1024), 1: _region(1, neurons=256, base=0x5000_0000)}
        small, large = _tenant("small"), _tenant("large")
        small.qos.max_neurons, large.qos.max_neurons = 256, 1024
        small.qos.max_synapses = 1024
        assert admission_check(small, regions, {"large": large}) == (True, "admitted")
        assert admission_check(large, regions, {"small": small}) == (True, "admitted")
        second = _tenant("second")
        second.qos.max_neurons = 1024
        answer = admission_check(second, regions, {"large": large})
        assert answer == (False, "regions_needed_by_waiting_tenants")
        large.region_id = 7  # It holds another region and waits for none.
        assert admission_check(second, regions, {"large": large}) == (True, "admitted")

    def test_a_tenant_that_never_fits_keeps_nobody_out(self) -> None:
        """A tenant larger than every region waits for ever and needs none of them."""
        giant = _tenant("giant")
        giant.qos.max_neurons = 1_000_000
        answer = admission_check(_tenant("new"), {0: _region(0)}, {"giant": giant})
        assert answer == (True, "admitted")
