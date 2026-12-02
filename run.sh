#!/usr/bin/env bash
set -euo pipefail

diretorio_script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ambiente_local=false
if [[ -z ${PYTHON_BIN:-} ]]; then
    ambiente_local=true
    ambiente="$diretorio_script/.venv"
    PYTHON_BIN="$ambiente/bin/python"

    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Criando ambiente virtual em $ambiente..." >&2
        python3 -m venv "$ambiente"
    fi

    if ! "$PYTHON_BIN" -c 'import kagglehub, matplotlib, numpy, pandas, sklearn' >/dev/null 2>&1; then
        echo "Instalando as dependências do Trabalho 2..." >&2
        if ! "$PYTHON_BIN" -m pip install kagglehub matplotlib numpy pandas scikit-learn; then
            echo "A instalação falhou. Verifique o erro do pip acima ou indique um Python com as dependências via PYTHON_BIN." >&2
            exit 1
        fi
    fi
fi

dispositivo=gpu
mostrar_ajuda=false
argumentos=("$@")
for ((i = 0; i < ${#argumentos[@]}; i++)); do
    case ${argumentos[i]} in
        --dispositivo) dispositivo=${argumentos[i+1]:-}; i=$((i + 1)) ;;
        --dispositivo=*) dispositivo=${argumentos[i]#*=} ;;
        -h|--help) mostrar_ajuda=true ;;
        --) break ;;
    esac
done

if [[ $ambiente_local == true && $dispositivo == gpu && $mostrar_ajuda == false ]] &&
   ! "$PYTHON_BIN" -c 'from importlib.util import find_spec as f; raise SystemExit(not all(f(m) for m in ("cudf", "cuml", "cupy", "torch")))'; then
    echo "Instalando PyTorch e RAPIDS para CUDA 13..." >&2
    if ! TMPDIR="$ambiente" "$PYTHON_BIN" -m pip install --extra-index-url https://pypi.nvidia.com \
        'cudf-cu13==26.10.*' 'cuml-cu13==26.10.*' 'numba-cuda[cu13]' 'torch==2.15.0'; then
        echo "A instalação CUDA falhou. Confira o erro do pip ou execute com --dispositivo cpu." >&2
        exit 1
    fi
fi

exec "$PYTHON_BIN" "$diretorio_script/trabalho2.py" "$@"
