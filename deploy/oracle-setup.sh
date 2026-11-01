#!/usr/bin/env bash
# One-command setup (and update) of Spectra on a fresh Ubuntu server.
# Target: Oracle Cloud "Always Free" Ampere A1 VM (2 OCPU, 12 GB RAM), Ubuntu 22.04/24.04.
#
#   export GITHUB_TOKEN=<read-only token for the repo>      # needed while the repo is private
#   curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
#     https://raw.githubusercontent.com/Ahmeds168/video-sentiment-analyzer/main/deploy/oracle-setup.sh | bash
#
# Run the same command again later to update to the latest code.
# Optional:  SPECTRA_PASSWORD=yourpassword   (otherwise one is generated and kept)
#            VSA_HF_TOKEN=hf_...              (better speaker separation with pyannote)
set -euo pipefail

REPO_PATH="${REPO_PATH:-github.com/Ahmeds168/video-sentiment-analyzer}"
REPO="https://$REPO_PATH"
if [ -n "${GITHUB_TOKEN:-}" ]; then AUTH_REPO="https://x-access-token:${GITHUB_TOKEN}@$REPO_PATH"; else AUTH_REPO="$REPO"; fi
DIR="${DIR:-$HOME/video-sentiment-analyzer}"
PORT="${PORT:-80}"
PASS_FILE="$HOME/.spectra-password"

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

say "Installing Docker and git"
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
fi
command -v git >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq git; }

say "Adding 4 GB swap (safety margin while building)"
if ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

say "Getting the latest code"
if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull -q --ff-only "$AUTH_REPO" main
else
  git clone -q --depth 1 "$AUTH_REPO" "$DIR"
fi
git -C "$DIR" remote set-url origin "$REPO"     # never keep the token on disk
cd "$DIR"

say "Building the app (15-25 minutes the first time, a few minutes for updates)"
sudo docker build -t spectra .

if [ -n "${SPECTRA_PASSWORD:-}" ]; then
  echo "$SPECTRA_PASSWORD" > "$PASS_FILE"
elif [ ! -s "$PASS_FILE" ]; then
  tr -dc 'A-Za-z0-9' </dev/urandom | head -c 14 > "$PASS_FILE"
fi
chmod 600 "$PASS_FILE"
PASSWORD="$(cat "$PASS_FILE")"

say "Starting the app"
sudo docker rm -f spectra >/dev/null 2>&1 || true
sudo docker run -d --name spectra --restart unless-stopped \
  -p "$PORT":8000 -v spectra-data:/app/data \
  -e VSA_PASSWORD="$PASSWORD" \
  ${VSA_HF_TOKEN:+-e VSA_HF_TOKEN="$VSA_HF_TOKEN"} \
  spectra >/dev/null

say "Opening port $PORT in the server firewall"
if sudo iptables -L INPUT -n >/dev/null 2>&1; then
  if ! sudo iptables -C INPUT -p tcp --dport "$PORT" -j ACCEPT 2>/dev/null; then
    # Oracle's Ubuntu images end the INPUT chain with a REJECT rule: insert before it.
    LINE="$(sudo iptables -L INPUT --line-numbers -n | awk '/REJECT/ {print $1; exit}')"
    if [ -n "$LINE" ]; then
      sudo iptables -I INPUT "$LINE" -p tcp --dport "$PORT" -j ACCEPT
    else
      sudo iptables -A INPUT -p tcp --dport "$PORT" -j ACCEPT
    fi
    if command -v netfilter-persistent >/dev/null 2>&1; then sudo netfilter-persistent save >/dev/null 2>&1 || true; fi
  fi
fi

say "Waiting for the app to come up"
for _ in $(seq 1 90); do
  if curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then break; fi
  sleep 2
done
if ! curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
  echo "The app did not start. Last log lines:"; sudo docker logs --tail 40 spectra; exit 1
fi

IP="$(curl -fs --max-time 5 https://ifconfig.me || hostname -I | awk '{print $1}')"
URL_PORT=""
[ "$PORT" = "80" ] || URL_PORT=":$PORT"
cat <<EOF

  ✅ Spectra is running

  Open:      http://$IP$URL_PORT
  Password:  $PASSWORD      (any user name works)

  The first analysis downloads ~3 GB of models, so it takes a while.
  If the page does not open, add an Ingress Rule for TCP port $PORT in Oracle Cloud:
    Networking > Virtual Cloud Networks > your VCN > Security Lists > Default > Add Ingress Rules
    Source CIDR 0.0.0.0/0, Destination port $PORT

  Logs:    sudo docker logs -f spectra
  Update:  run the same setup command again
EOF
