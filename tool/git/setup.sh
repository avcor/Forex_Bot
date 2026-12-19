#!/usr/bin/env bash
# Run once after cloning: turns on the hooks in tool/git/hooks.
set -euo pipefail
cd "$(dirname "$0")/../.."
git config core.hooksPath tool/git/hooks
echo "Git hooks are on."
