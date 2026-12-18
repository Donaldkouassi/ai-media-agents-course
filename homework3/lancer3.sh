#!/bin/bash
# Devoir 3 (DataTalks.Club x Nebius) : 200 illustrations sur des Jobs Spot, une interruption, une reprise.
# Lancer depuis Terminal :  bash ~/projets/nebius-devoir3/lancer3.sh
# Le script peut être relancé : il reprend les Jobs, les images et les revues déjà faits.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.nebius/bin:$HOME/.local/bin:$PATH"
H2="$HOME/projets/nebius-devoir2"
REPO="$HOME/projets/production-ai-agents-for-media-generation"

etape() { printf '\n\033[1;34m==> %s\033[0m\n' "$1"; }

etape "1/4 · Code du cours"
if [ ! -f "$REPO/pyproject.toml" ]; then
  mkdir -p "$REPO"
  curl -sSL https://codeload.github.com/DataTalksClub/production-ai-agents-for-media-generation/tar.gz/refs/heads/main \
    | tar -xz -C "$REPO" --strip-components 1
fi
cp "$HERE/hw3_run.py" "$REPO/03-batch-media-generation-at-scale/code/hw3_run.py"
echo "Dépôt du cours : $REPO"

etape "2/4 · Clés (Token Factory pour le juge, bucket et profil AWS du devoir 2)"
ENV2="$REPO/02-multi-agent-media-workflows/code/.env"
touch "$ENV2" && chmod 600 "$ENV2"
if ! grep -q '^NEBIUS_API_KEY=v1\.' "$ENV2"; then
  grep '^NEBIUS_API_KEY=' "$H2/.env" >> "$ENV2"
fi
export BUCKET="$(grep '^BUCKET=' "$H2/.env" | cut -d= -f2)"
export AWS_PROFILE=nebius
echo "Bucket : $BUCKET · projet : $(nebius config get parent-id)"

etape "3/4 · Bibliothèques Python du cours"
cd "$REPO"
uv sync --extra notebooks
cd "$REPO/03-batch-media-generation-at-scale/code"
uv run python -c "import asyncio, module2; asyncio.run(module2.check_judge_account())"

etape "4/4 · 200 illustrations : 8 Jobs Spot de 25, interruption de g1, reprise, juge (30 à 60 min)"
uv run python hw3_run.py 2>&1 | tee "$HERE/run.log"

etape "Vérification : rien ne doit rester allumé"
nebius ai job list || true
nebius ai endpoint list || true
cp -f runs/hw3/hw3-abidjan/summary.json runs/hw3/hw3-abidjan/reviews.json "$HERE/" 2>/dev/null || true
cp -f runs/hw3/hw3-abidjan/contact-sheet.png runs/hw3/hw3-abidjan/orders.csv "$HERE/" 2>/dev/null || true
echo
echo "Terminé. Dis à Claude « c'est fini »."
