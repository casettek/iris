#!/usr/bin/env bash
# Is the Raster checkout beside this repository (`../raster`) the commit this
# repository is built on? RASTER_REVISION, at the root, names that commit.
# Every crate here that uses Raster takes it from that checkout by path, so
# another commit there gives another build, or none.
# See docs/protocol/development.md.
set -uo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raster="$repo_root/../raster"
wanted="$(tr -d '[:space:]' < "$repo_root/RASTER_REVISION")"

if ! found="$(git -C "$raster" rev-parse HEAD 2>/dev/null)"; then
    echo "no Raster checkout at $raster"
    exit 1
fi
status=0
if [ "$found" != "$wanted" ]; then
    echo "the Raster checkout is at $found"
    echo "this repository is built on $wanted (RASTER_REVISION)"
    echo "to move the checkout: git -C ../raster checkout $wanted"
    status=1
fi
# A changed file there is not that commit either. Untracked files are left out:
# a build leaves some.
changed="$(git -C "$raster" status --porcelain --untracked-files=no)"
if [ -n "$changed" ]; then
    echo "the Raster checkout has changed files:"
    echo "$changed"
    status=1
fi
[ $status -eq 0 ] && echo "the Raster checkout is at $wanted"
exit $status
