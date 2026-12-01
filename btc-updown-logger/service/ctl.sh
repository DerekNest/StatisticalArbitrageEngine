#!/bin/bash
# Control the read-only collector as a launchd user agent. It is bootstrapped from this repo
# folder (the plist is not copied into ~/Library/LaunchAgents), so it survives closing the
# terminal and restarts on failure, but does not come back after a logout or reboot unless
# you run `install-login`.
#
#   service/ctl.sh start | stop | restart | status | logs | install-login | uninstall-login
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="local.btcud.collector"
PLIST="$ROOT/service/$LABEL.plist"
DOMAIN="gui/$(id -u)"
LOGDIR="$ROOT/data/logs"
LOGIN_PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

write_plist() {
  mkdir -p "$LOGDIR"
  cat > "$PLIST" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <!-- caffeinate -i -m -s: no idle sleep, no disk idle sleep, no system sleep while on AC. -->
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/caffeinate</string><string>-ims</string>
    <string>$ROOT/.venv/bin/python</string><string>-m</string><string>btcud</string><string>run</string>
  </array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>EnvironmentVariables</key>
  <dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$LOGDIR/collector.out.log</string>
  <key>StandardErrorPath</key><string>$LOGDIR/collector.err.log</string>
</dict>
</plist>
PLISTEOF
}

case "${1:-status}" in
  start)
    write_plist
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    launchctl kickstart "$DOMAIN/$LABEL"
    echo "started $LABEL"
    ;;
  stop)
    launchctl bootout "$DOMAIN/$LABEL" && echo "stopped $LABEL"
    ;;
  restart)
    "$0" stop || true
    "$0" start
    ;;
  status)
    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "state|pid|last exit|runs" || echo "not loaded"
    "$ROOT/.venv/bin/python" -m btcud status
    ;;
  logs)
    tail -n 50 "$LOGDIR/collector.out.log" "$LOGDIR/collector.err.log"
    ;;
  install-login)
    write_plist
    mkdir -p "$HOME/Library/LaunchAgents"
    cp "$PLIST" "$LOGIN_PLIST"
    echo "copied to $LOGIN_PLIST: the agent now also loads at every login"
    ;;
  uninstall-login)
    rm -f "$LOGIN_PLIST" && echo "removed $LOGIN_PLIST"
    ;;
  *)
    echo "usage: $0 start|stop|restart|status|logs|install-login|uninstall-login" >&2
    exit 2
    ;;
esac
