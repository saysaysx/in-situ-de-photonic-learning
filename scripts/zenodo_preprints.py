#!/usr/bin/env python3
"""Upload the four bilingual article PDFs as Zenodo preprint records.

Zenodo's GitHub integration archives a GitHub release as a software snapshot
(ZIP). To make the articles themselves visible on Zenodo as publication/preprint
records with individual PDF files, create separate Zenodo depositions for them
and link them to the software concept DOI.

Usage:
    ZENODO_TOKEN=... python3 scripts/zenodo_preprints.py --publish
    ZENODO_TOKEN=... python3 scripts/zenodo_preprints.py --sandbox --publish

The token needs the deposit:write and deposit:actions scopes.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOFTWARE_DOI = "10.5281/zenodo.25661276"
REPO_URL = "https://github.com/saysaysx/in-situ-de-photonic-learning"

ARTICLES = [
    {
        "file": "paper/manuscript_de_v6_en.pdf",
        "title": "Beyond Gaussian Photodetector Noise and Learning in MZI Phase Space: Thermal/Shot Noise, Direct Phase-Angle Parameterisation, and Their Prospects for In-Situ Photonic Training",
        "language": "eng",
        "description": (
            "<p>English edition of article v6. In-situ training of photonic neural networks uses "
            "forward passes through a physical chip to account for weight quantisation, static "
            "fabrication drift and photodetector noise. The work proposes In-situ DE-ΔY "
            "(Differential Evolution in Activation Space), replacing linear LM-ΔY target "
            "backpropagation with population-based search for a non-linear target scored by direct "
            "forward passes through the noisy chip, plus analytical Ridge pseudoinverse and "
            "orthogonal Procrustes/MZI M-steps. v6 adds a thermal+shot heteroscedastic detector "
            "noise model and direct MZI phase-angle training (Reck/Givens mesh, Phase-QAT). "
            "Full GPU experiments on CIFAR-10 and MNIST and extended MZI experiments are reported.</p>"
        ),
        "keywords": ["photonic neural networks", "in-situ training", "DE-ΔY", "thermal noise",
                     "shot noise", "MZI phase-angle training", "Reck mesh", "QAT", "Sim-to-Real gap"],
    },
    {
        "file": "paper/manuscript_de_v6.pdf",
        "title": "Шумы фоточипа за пределами гауссовой модели и обучение в пространстве фаз MZI: тепловые и дробовые шумы, прямая фазо-угловая параметризация и её перспективы для in-situ фотонного обучения",
        "language": "rus",
        "description": (
            "<p>Русская редакция статьи v6. Предложен строго forward-only in-situ метод DE-ΔY: "
            "линейный обратный проброс LM-ΔY заменён популяционным поиском нелинейной цели в "
            "пространстве активаций; веса обновляются аналитически через Ridge-псевдообращение или "
            "ортогональную проекцию Прокруста/MZI. В v6 добавлены тепловая+дробовая модель шума "
            "фотодетектора и прямое обучение углам фаз MZI-мешей (Reck/Givens, Phase-QAT). "
            "Приведены полные GPU-эксперименты на CIFAR-10 и MNIST и расширенный MZI-эксперимент.</p>"
        ),
        "keywords": ["фотонные нейросети", "in-situ обучение", "DE-ΔY", "тепловой шум",
                     "дробовой шум", "MZI-меш", "Phase-QAT", "Sim-to-Real gap"],
    },
    {
        "file": "paper/manuscript_de_v5_en.pdf",
        "title": "Breaking the Linearisation Barrier in In-Situ Photonic Learning: Forward-Only Evolutionary ΔY Search and Orthogonal MZI Weight Updates",
        "language": "eng",
        "description": (
            "<p>English edition of article v5. Introduces In-situ DE-ΔY, a strictly forward-only "
            "in-situ training method for photonic neural networks that replaces linear LM-ΔY target "
            "propagation with population-based search in activation space, plus Ridge pseudoinverse "
            "and orthogonal Procrustes/MZI M-steps. Full GPU benchmark on CIFAR-10 and MNIST "
            "(six methods, four chip-degradation regimes, three seeds, 15 epochs), hybrid fine-tuning, "
            "alternative fine-tuning methods, residual shortcuts, Forward-Forward, EMA and 5-layer MLP "
            "experiments.</p>"
        ),
        "keywords": ["photonic neural networks", "in-situ training", "DE-ΔY", "forward-only learning",
                     "orthogonal MZI updates", "Procrustes", "CIFAR-10", "MNIST"],
    },
    {
        "file": "paper/manuscript_de_v5.pdf",
        "title": "Преодоление линейного барьера в in-situ обучении фотонных нейросетей: эволюционный прямой поиск нелинейного ΔY (In-situ DE-ΔY) и ортогональные MZI-обновления",
        "language": "rus",
        "description": (
            "<p>Русская редакция статьи v5. Представлен строго forward-only in-situ метод DE-ΔY для "
            "обучения фотонных нейросетей, заменяющий линейный обратный проброс целевых активаций "
            "популяционным поиском нелинейной цели по прямым проходам через зашумлённый чип, и два "
            "аналитических M-шага: Ridge-псевдообращение и ортогональная проекция Прокруста/MZI. "
            "Полный GPU-бенчмарк на CIFAR-10 и MNIST, гибридное дообучение, альтернативные методы "
            "дообучения, residual-связи, Forward-Forward, EMA и 5-слойная MLP.</p>"
        ),
        "keywords": ["фотонные нейросети", "in-situ обучение", "DE-ΔY", "ортогональные MZI-обновления",
                     "Procrustes", "CIFAR-10", "MNIST"],
    },
]


def request_json(url: str, token: str, method: str = "GET", payload=None, raw: bytes | None = None,
                 content_type: str = "application/json"):
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    data = None
    if raw is not None:
        data = raw
        headers["Content-Type"] = content_type
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org")
    ap.add_argument("--publish", action="store_true", help="Publish records after upload")
    ap.add_argument("--token", default=os.environ.get("ZENODO_TOKEN", ""))
    args = ap.parse_args()
    if not args.token:
        raise SystemExit("ZENODO_TOKEN is not set")
    base = "https://sandbox.zenodo.org/api" if args.sandbox else "https://zenodo.org/api"
    created = []
    for meta in ARTICLES:
        pdf = (ROOT / meta["file"]).resolve()
        if not pdf.is_file():
            raise FileNotFoundError(pdf)
        dep = request_json(f"{base}/deposit/depositions", args.token, method="POST", payload={})
        dep_id = dep["id"]
        bucket = dep["links"]["bucket"]
        request_json(f"{bucket}/{pdf.name}", args.token, method="PUT", raw=pdf.read_bytes(),
                     content_type="application/pdf")
        metadata = {
            "upload_type": "publication",
            "publication_type": "preprint",
            "title": meta["title"],
            "description": meta["description"],
            "creators": [{"name": "Sukhanov, Alexander", "affiliation": "Independent Researcher"}],
            "keywords": meta["keywords"],
            "license": "cc-by-4.0",
            "language": meta["language"],
            "related_identifiers": [
                {"identifier": SOFTWARE_DOI, "relation": "isSupplementTo", "scheme": "doi"},
                {"identifier": REPO_URL, "relation": "isSupplementedBy", "scheme": "url"},
            ],
        }
        request_json(f"{base}/deposit/depositions/{dep_id}", args.token, method="PUT",
                     payload={"metadata": metadata})
        if args.publish:
            request_json(f"{base}/deposit/depositions/{dep_id}/actions/publish", args.token, method="POST")
        record = request_json(f"{base}/deposit/depositions/{dep_id}", args.token)
        doi = record.get("doi", "unpublished")
        created.append({"file": meta["file"], "id": dep_id, "doi": doi,
                        "url": record.get("links", {}).get("html", "")})
        print(f"{meta['file']} -> {doi}")
    print(json.dumps(created, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
