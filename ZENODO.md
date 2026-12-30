# Zenodo: software record, articles and preprints

## What Zenodo archives automatically from GitHub

The GitHub–Zenodo integration archives each GitHub release as a repository
snapshot (ZIP) and creates a software record. `.zenodo.json` controls the
record metadata (title, description, creators, keywords, license, related
identifiers). GitHub release assets (PDFs) are not converted into separate
Zenodo files automatically.

## Current release metadata

- Software record: GitHub-Zenodo integration (concept DOI `10.5281/zenodo.25661276`).
- `.zenodo.json` contains the full abstract, the v5/v6 results summary, the
  Russian summary, and links to all four article PDFs/Markdown files.
- `related_identifiers` links the software record to the four PDFs with
  relation `isDocumentedBy`.

## Articles as separate Zenodo preprint records

To have the articles themselves listed and previewed on Zenodo as
publication/preprint records with individual PDF files:

1. Create four Zenodo deposition records of type
   **Publication → Preprint** (v5 EN, v5 RU, v6 EN, v6 RU).
2. Upload the corresponding PDF:
   `paper/manuscript_de_v6_en.pdf`, `paper/manuscript_de_v6.pdf`,
   `paper/manuscript_de_v5_en.pdf`, `paper/manuscript_de_v5.pdf`.
3. Set `Related identifiers`:
   - `10.5281/zenodo.25661276`, relation `isSupplementTo` (software concept DOI);
   - repository URL `https://github.com/saysaysx/in-situ-de-photonic-learning`.
4. License: CC-BY-4.0 for the articles; language: `eng` or `rus`.
5. Publish each record. Copy the resulting preprint DOIs into:
   - `.zenodo.json` → `related_identifiers` (relation `isDocumentedBy` or `isSupplementedBy`);
   - `README.md` and `CITATION.cff`;
   - the articles' arXiv/preprint fields if submitted to arXiv/other servers.

### Scripted upload

```bash
# requires ZENODO_TOKEN with deposit:write and deposit:actions scopes
ZENODO_TOKEN=... python3 scripts/zenodo_preprints.py --publish
# test first in the Zenodo sandbox:
ZENODO_TOKEN=... python3 scripts/zenodo_preprints.py --sandbox --publish
```

The script creates one preprint deposition per PDF, uploads the PDF, sets
metadata, links it to the software concept DOI and (with `--publish`) publishes
it, printing the resulting DOIs.

## arXiv / other preprint servers

Zenodo preprints are already citable with DOIs. For arXiv you additionally need
an author-owned arXiv account (and endorsement for some categories); upload the
English PDF/LaTeX source and metadata there, then add the resulting arXiv DOI
(e.g. `10.48550/arXiv.XXXX.XXXXX`) to `.zenodo.json` `related_identifiers` and
`README.md`.
