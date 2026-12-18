"""Découpage de documents en chunks avec chevauchement (overlap)."""
from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Découpe ``text`` en morceaux d'au plus ``chunk_size`` caractères.

    Les coupures sont faites, quand c'est possible, sur un espace proche de
    la limite pour ne pas casser les mots. Deux chunks consécutifs partagent
    environ ``overlap`` caractères de contexte, ce qui évite de perdre une
    information située à la frontière entre deux chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit vérifier 0 <= overlap < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Reculer jusqu'au dernier espace pour ne pas couper un mot,
            # sauf si cela réduirait le chunk de plus de moitié.
            space = cleaned.rfind(" ", start + chunk_size // 2, end)
            if space > start:
                end = space
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        # Avancer en gardant `overlap` caractères de contexte, aligné
        # sur un début de mot.
        next_start = max(end - overlap, start + 1)
        space = cleaned.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks
