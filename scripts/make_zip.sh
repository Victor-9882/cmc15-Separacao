#!/usr/bin/env bash
# Gera o zip de entrega: grupoX_exame.zip
#
# Uso (da raiz do repositório):
#     bash scripts/make_zip.sh 7                    # -> grupo7_exame.zip
#     bash scripts/make_zip.sh 7 relatorio.pdf      # inclui o PDF do relatório
#
# Conteúdo: código (src/, scripts/, tests/, notebooks/, separar.py), configs/,
# README.md, requirements.txt, pytest.ini, os checkpoints finais
# (unet_best.pt, unet_noskip_best.pt, nmf_dicts.npz) e results/ SEM as
# estimativas brutas (results/estimates/, results/metrics_cache/) e sem os
# testes de fumaça (results/smoke_*). O PDF do relatório entra se for passado
# como 2º argumento ou se existir um relatorio*.pdf na raiz.
#
# Ficam de fora: data/, .venv/, checkpoints/*_last.pt e os arquivos internos do
# grupo (AI_USAGE_LOG.md, notas_para_o_grupo.md).

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "uso: bash scripts/make_zip.sh NUMERO_DO_GRUPO [relatorio.pdf]" >&2
    exit 1
fi
GRUPO="$1"
PDF="${2:-}"
cd "$(dirname "$0")/.."
NOME="grupo${GRUPO}_exame"
ZIP="${NOME}.zip"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
DEST="$STAGE/$NOME"
mkdir -p "$DEST"

# Código e documentação.
cp -r src scripts tests notebooks configs "$DEST/"
cp separar.py README.md requirements.txt pytest.ini "$DEST/"
find "$DEST" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$DEST" -name ".gitkeep" -delete

# Checkpoints finais (avisa se algum faltar).
mkdir -p "$DEST/checkpoints"
for f in unet_best.pt unet_noskip_best.pt nmf_dicts.npz; do
    if [ -f "checkpoints/$f" ]; then
        cp "checkpoints/$f" "$DEST/checkpoints/"
    else
        echo "[aviso] checkpoints/$f não existe: fica fora do zip" >&2
    fi
done

# Resultados sem as estimativas brutas e sem os testes de fumaça.
if [ -d results ]; then
    mkdir -p "$DEST/results"
    (cd results && find . -type f \
        ! -path "./estimates/*" ! -path "./metrics_cache/*" ! -path "./smoke_*" ! -name ".gitkeep" \
        -exec cp --parents {} "$DEST/results/" \;)
fi

# Relatório.
if [ -z "$PDF" ]; then
    PDF="$(ls relatorio*.pdf 2>/dev/null | head -1 || true)"
fi
if [ -n "$PDF" ] && [ -f "$PDF" ]; then
    cp "$PDF" "$DEST/"
else
    echo "[aviso] PDF do relatório não encontrado: fica fora do zip" >&2
fi

rm -f "$ZIP"
(cd "$STAGE" && zip -qr "$OLDPWD/$ZIP" "$NOME")
echo "Gerado: $ZIP ($(du -h "$ZIP" | cut -f1))"
unzip -l "$ZIP" | tail -1
