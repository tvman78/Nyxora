'use strict';
// The macOS update swap, kept free of Electron so CI can run it against a real DMG (scripts/ci-mac-update-test.mjs).
// Run as: bash install.sh <pid of Nyxora> <installed Nyxora.app> <new Nyxora.app>
// Waits for Nyxora to quit, swaps in the new version (restoring the old one if the copy fails) and reopens it.
const script = [
  '#!/bin/bash',
  'PID="$1"; APP="$2"; NEW="$3"',
  'for i in $(seq 1 120); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done',
  'rm -rf "$APP.old"',
  'if mv "$APP" "$APP.old" && /usr/bin/ditto "$NEW" "$APP"; then rm -rf "$APP.old" "$NEW"; else rm -rf "$APP"; mv "$APP.old" "$APP"; exit 1; fi',
  '/usr/bin/xattr -dr com.apple.quarantine "$APP" 2>/dev/null',
  '[ -n "$NYXORA_NO_REOPEN" ] || /usr/bin/open "$APP"',
  '',
].join('\n');

module.exports = { script };
