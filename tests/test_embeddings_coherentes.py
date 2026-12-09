"""El índice FAISS y el motor usan el mismo modelo de embeddings.

Caso real (hasta 2026-12-09): process_manual.py construía con e5-large (1024
dimensiones) y rag_engine.py consultaba con e5-base (768). El índice vivo era
de 768 porque se había regenerado a mano en junio; volver a pasar setup.sh lo
habría dejado en 1024 y el chatbot habría fallado en todas las búsquedas.
"""
import sys
from pathlib import Path

import faiss
import pytest
from transformers import AutoConfig

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import process_manual  # noqa: E402
import rag_engine  # noqa: E402


def test_construir_y_consultar_usan_el_mismo_modelo():
    assert process_manual.EMBEDDINGS_MODEL == rag_engine.EMBEDDINGS_MODEL


@pytest.mark.parametrize("lang", sorted(p.name for p in (RAIZ / "faiss_index").iterdir()
                                        if (p / "index.faiss").exists()))
def test_el_indice_tiene_la_dimension_del_modelo(lang):
    dim = AutoConfig.from_pretrained(rag_engine.EMBEDDINGS_MODEL,
                                     local_files_only=True).hidden_size
    indice = faiss.read_index(str(RAIZ / "faiss_index" / lang / "index.faiss"))
    assert indice.d == dim, f"faiss_index/{lang}: {indice.d} dimensiones, el modelo da {dim}"
