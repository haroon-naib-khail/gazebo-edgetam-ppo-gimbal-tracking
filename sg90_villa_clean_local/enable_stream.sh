#!/usr/bin/env bash
set -euo pipefail
gz topic -t /camera/image/enable_streaming -m gz.msgs.Boolean -p 'data: true'
