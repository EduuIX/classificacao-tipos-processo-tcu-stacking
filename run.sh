#!/usr/bin/env bash
set -euo pipefail

diretorio_script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

usar_uv=false
dispositivo=gpu
mostrar_ajuda=false
argumentos=()
fim_opcoes=false
while (($#)); do
    if [[ $fim_opcoes == false ]]; then
        case $1 in
            --uv) usar_uv=true; shift; continue ;;
            --dispositivo) dispositivo=${2:-} ;;
            --dispositivo=*) dispositivo=${1#*=} ;;
            -h|--help) mostrar_ajuda=true ;;
            --) fim_opcoes=true ;;
        esac
    fi
    argumentos+=("$1")
    shift
done

if [[ $usar_uv == true ]] && ! command -v uv >/dev/null 2>&1; then
    echo "A opção --uv foi indicada, mas o uv não foi encontrado no PATH." >&2
    exit 1
fi

instalar() {
    if [[ $usar_uv == true ]]; then
        uv pip install --python "$PYTHON_BIN" --index-strategy unsafe-best-match "$@"
    else
        if ! "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
            "$PYTHON_BIN" -m ensurepip --upgrade >&2
        fi
        "$PYTHON_BIN" -m pip install "$@"
    fi
}

ambiente_local=false
if [[ -z ${PYTHON_BIN:-} ]]; then
    ambiente_local=true
    ambiente="$diretorio_script/.venv"
    PYTHON_BIN="$ambiente/bin/python"

    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Criando ambiente virtual em $ambiente..." >&2
        if [[ $usar_uv == true ]]; then
            uv venv "$ambiente"
        else
            python3 -m venv "$ambiente"
        fi
    fi

    if ! "$PYTHON_BIN" -c 'import kagglehub, matplotlib, nltk, numpy, pandas, sklearn' >/dev/null 2>&1; then
        echo "Instalando as dependências do Trabalho 2..." >&2
        if ! instalar kagglehub matplotlib nltk numpy pandas scikit-learn; then
            echo "A instalação falhou. Verifique o erro acima ou indique um Python com as dependências via PYTHON_BIN." >&2
            exit 1
        fi
    fi
fi

if [[ $ambiente_local == true && $dispositivo == gpu && $mostrar_ajuda == false ]] &&
   ! "$PYTHON_BIN" -c 'from importlib.util import find_spec as f; raise SystemExit(not all(f(m) for m in ("cudf", "cuml", "cupy", "torch")))'; then
    echo "Instalando PyTorch e RAPIDS para CUDA 13..." >&2
    if ! TMPDIR="$ambiente" instalar --extra-index-url https://pypi.nvidia.com \
        'cudf-cu13==26.10.*' 'cuml-cu13==26.10.*' 'numba-cuda[cu13]' 'torch==2.15.0'; then
        echo "A instalação CUDA falhou. Confira o erro acima ou execute com --dispositivo cpu." >&2
        exit 1
    fi
fi

exec "$PYTHON_BIN" "$diretorio_script/trabalho2.py" "${argumentos[@]}"
