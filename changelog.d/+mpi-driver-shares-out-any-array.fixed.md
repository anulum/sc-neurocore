<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`MPIDriver.scatter_workload` and `gather_results` worked on several ranks only for arrays with one axis whose length
was a multiple of the number of ranks. Ten items on four ranks were an error on the root rank, for which the other
ranks waited without end, and so were arrays with rows and a workload given on the root rank alone. Now an array of
any shape and of any type without Python objects is split along its first axis, the first ranks get one row more where
it is not even, and an array that cannot be sent is an error on every rank. A run on one rank refuses the same values:
None, a single number and an array of Python objects were handed back as they were, and a list is returned as an array.
