#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
python -m test.critic_test.run smoke
