#!/bin/bash
# Run a PowerShell script (from stdin) on gojo over SSH. Usage: tools/gojo.sh <<'PS' ... PS
set -e
PS="\$ProgressPreference='SilentlyContinue'; \$ErrorActionPreference='Continue'
$(cat)"
ENC=$(printf '%s' "$PS" | iconv -t UTF-16LE | base64)
ssh -o BatchMode=yes gojo "powershell -NoProfile -NonInteractive -OutputFormat Text -EncodedCommand $ENC" 2>&1 | tr -d '\r\000' | grep -v '^#< CLIXML' | sed 's/<Objs Version.*//'
