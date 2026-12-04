#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio coverage policy revision and materialization

set -euo pipefail

# Resolve the accepted commit for this event, independently of a candidate branch tip.
coverage_base() {
    local event="$1" ref="$2" default_branch="$3" protected="$4" pr_base="$5" before="$6" base
    if [[ "$event" == pull_request ]]; then
        base="$pr_base"
    elif [[ "$event" == push && "$ref" == "refs/heads/$default_branch" ]]; then
        if [[ "$before" =~ ^0*$ ]]; then
            base="$(git rev-parse --verify HEAD^)"
        else
            base="$before"
        fi
    else
        base="$(git merge-base HEAD "$protected")"
        if [[ "$event" == workflow_dispatch && "$base" == "$(git rev-parse HEAD)" ]]; then
            base="$(git rev-parse --verify HEAD^)"
        fi
    fi
    if [[ ! "$base" =~ ^[[:xdigit:]]{40}$ || "$base" =~ ^0+$ ]]; then
        echo "The Studio coverage base must be an accepted full commit." >&2
        return 2
    fi
    git merge-base --is-ancestor "$base" HEAD
    printf '%s\n' "$base"
}

# Copy the accepted verifier and only its declared transitive modules.
materialize_policy() {
    local base="$1" protected="$2" destination="$3" source
    local prefix="studio/frontend/scripts" file
    local -a modules=(
        coverage-ratchet.ts
        coverage-ratchet-base.ts
        coverage-ranges.ts
        coverage-scope.ts
        coverage-ledger.ts
    )
    git merge-base --is-ancestor "$base" HEAD
    if git merge-base --is-ancestor "$base" "$protected" &&
        git cat-file -e "$base:$prefix/coverage-ratchet.ts" 2>/dev/null; then
        source="$base"
    elif git cat-file -e "$protected:$prefix/coverage-ratchet.ts" 2>/dev/null; then
        source="$protected"
    else
        if git cat-file -e "$protected:tools/studio_coverage_policy.sh" 2>/dev/null; then
            echo "The accepted revision lost its Studio coverage verifier." >&2
            return 2
        fi
        # The first adoption has no verifier on protected history. The workflow
        # and policy paths need independent approval before this commit can land.
        source="$(git rev-parse HEAD)"
        echo "Studio coverage bootstrap from $source requires independent approval." >&2
    fi
    mkdir -p "$destination"
    printf '%s\n' '{"type":"module"}' > "$destination/package.json"
    for file in "${modules[@]}"; do
        git show "$source:$prefix/$file" > "$destination/$file"
    done
    printf '%s\n' "$source"
}

case "${1:-}:$#" in
    resolve:7) coverage_base "$2" "$3" "$4" "$5" "$6" "$7" ;;
    materialize:4) materialize_policy "$2" "$3" "$4" ;;
    *)
        echo "Use resolve EVENT REF DEFAULT_BRANCH PROTECTED PR_BASE BEFORE or materialize BASE PROTECTED DESTINATION." >&2
        exit 2
        ;;
esac
