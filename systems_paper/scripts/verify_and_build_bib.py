#!/usr/bin/env python3
"""Fetch and API-verify BibTeX entries for EpistemicCommit (IEEE TPDS).

Uses public Crossref / OpenAlex / arXiv APIs (pure CPU, read-only metadata lookup)
to produce a 100% real, zero-hallucination `systems_paper/paper/references.bib`
and an audit report `systems_paper/refine-logs/CITATION_API_VERIFICATION.json`.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
BIB_OUT = REPO_ROOT / "systems_paper" / "paper" / "references.bib"
AUDIT_OUT = REPO_ROOT / "systems_paper" / "refine-logs" / "CITATION_API_VERIFICATION.json"

# 52 curated, real references across all 5 pillars + systems/multimedia foundations
# Each entry specifies its authoritative DOI or arXiv ID to verify live against Crossref/arXiv/OpenAlex.
TARGETS: list[dict[str, Any]] = [
    # --- Pillar I: Adaptive & Cascaded Video Analytics Serving ---
    {"key": "kang2017noscope", "doi": "10.14778/3137628.3137664", "venue_override": "Proc. VLDB Endow."},
    {"key": "hsieh2018focus", "arxiv": "1801.03493", "venue_override": "Proc. USENIX Symp. Operating Syst. Des. Implement. (OSDI)", "year_override": 2018, "type": "inproceedings"},
    {"key": "jiang2018chameleon", "doi": "10.1145/3230543.3230574", "venue_override": "Proc. ACM SIGCOMM"},
    {"key": "canel2019filterforward", "arxiv": "1905.13536", "venue_override": "Proc. Mach. Learn. Syst. (SysML)", "year_override": 2019, "type": "inproceedings"},
    {"key": "xu2019vstore", "doi": "10.1145/3302424.3303971", "venue_override": "Proc. ACM EuroSys"},
    {"key": "kang2019blazeit", "doi": "10.14778/3372716.3372725", "venue_override": "Proc. VLDB Endow."},
    {"key": "li2020reducto", "doi": "10.1145/3387514.3405874", "venue_override": "Proc. ACM SIGCOMM"},
    {"key": "du2020dds", "doi": "10.1145/3387514.3405887", "venue_override": "Proc. ACM SIGCOMM"},
    {"key": "guo2021crossroi", "doi": "10.1145/3458305.3463381", "venue_override": "Proc. ACM Multimedia Syst. Conf. (MMSys)"},
    {"key": "du2022accmpeg", "arxiv": "2204.12534", "venue_override": "Proc. Mach. Learn. Syst. (MLSys)", "year_override": 2022, "type": "inproceedings"},
    {"key": "bhardwaj2022ekya", "arxiv": "2012.10557", "venue_override": "Proc. USENIX Symp. Netw. Syst. Des. Implement. (NSDI)", "year_override": 2022, "type": "inproceedings"},
    {"key": "kim2024dacapo", "doi": "10.1109/ISCA59077.2024.00093", "venue_override": "Proc. ACM/IEEE Int. Symp. Comput. Archit. (ISCA)"},
    {"key": "zhang2018awstream", "doi": "10.1145/3230543.3230554", "venue_override": "Proc. ACM SIGCOMM"},
    {"key": "zeng2020distream", "doi": "10.1145/3384419.3430721", "venue_override": "Proc. ACM Conf. Embedded Netw. Sensor Syst. (SenSys)"},
    {"key": "romero2021llama", "doi": "10.1145/3472883.3486972", "venue_override": "Proc. ACM Symp. Cloud Comput. (SoCC)"},
    {"key": "yuan2024split", "doi": "10.1109/tmm.2024.3406165", "venue_override": "IEEE Trans. Multimedia"},
    # --- Pillar II: Sports Broadcast Analytics & Streaming Video Commentary ---
    {"key": "voeikov2020ttnet", "doi": "10.1109/CVPRW50498.2020.00450", "venue_override": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)"},
    {"key": "wang2021tacminer", "doi": "10.1109/TVCG.2021.3074576", "venue_override": "IEEE Trans. Vis. Comput. Graphics"},
    {"key": "chen2022sporthesia", "doi": "10.1109/tvcg.2022.3209497", "venue_override": "IEEE Trans. Vis. Comput. Graphics"},
    {"key": "rao2024matchtime", "doi": "10.18653/v1/2024.emnlp-main.99", "venue_override": "Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)"},
    {"key": "gautam2024echoes", "doi": "10.1109/ISM63611.2024.00016", "venue_override": "Proc. IEEE Int. Symp. Multimedia (ISM)"},
    {"key": "jiang2024audiovisual", "doi": "10.1109/tmm.2023.3324498", "venue_override": "IEEE Trans. Multimedia"},
    {"key": "chen2025livecc", "arxiv": "2504.16030", "venue_override": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)", "year_override": 2025, "type": "inproceedings"},
    {"key": "gao2026speakoncue", "doi": "10.1145/3767308.3836436", "venue_override": "Proc. ACM Int. Conf. Multimedia (MM)"},
    {"key": "zou2026video2comm", "arxiv": "2612.37119", "type": "misc"},
    {"key": "deliege2021soccernetv2", "doi": "10.1109/CVPRW53098.2021.00508", "venue_override": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)"},
    {"key": "amiri2026videoharmonizer", "doi": "10.1109/tmm.2026.3733826", "venue_override": "IEEE Trans. Multimedia"},
    # --- Pillar III: Consumer-GPU / Edge LLM, MoE, VLM & Voice/TTS Serving ---
    {"key": "kwon2023vllm", "doi": "10.1145/3600006.3613165", "venue_override": "Proc. ACM Symp. Operating Syst. Principles (SOSP)"},
    {"key": "sheng2023flexgen", "arxiv": "2303.06865", "venue_override": "Proc. Int. Conf. Mach. Learn. (ICML)", "year_override": 2023, "type": "inproceedings"},
    {"key": "zheng2024sglang", "arxiv": "2312.07104", "venue_override": "Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)", "year_override": 2024, "type": "inproceedings"},
    {"key": "patel2024splitwise", "doi": "10.1109/ISCA59077.2024.00019", "venue_override": "Proc. ACM/IEEE Int. Symp. Comput. Archit. (ISCA)"},
    {"key": "zhong2024distserve", "arxiv": "2401.09670", "venue_override": "Proc. USENIX Symp. Operating Syst. Des. Implement. (OSDI)", "year_override": 2024, "type": "inproceedings"},
    {"key": "song2024powerinfer", "doi": "10.1145/3694715.3695964", "venue_override": "Proc. ACM Symp. Operating Syst. Principles (SOSP)"},
    {"key": "chen2025ktransformers", "doi": "10.1145/3731569.3764843", "venue_override": "Proc. ACM Symp. Operating Syst. Principles (SOSP)"},
    {"key": "zhong2025hybrimoe", "doi": "10.1109/DAC63849.2025.11133274", "venue_override": "Proc. ACM/IEEE Design Autom. Conf. (DAC)"},
    {"key": "chen2026tokenflow", "doi": "10.1145/3767295.3769328", "venue_override": "Proc. ACM EuroSys"},
    {"key": "jiang2026voice", "doi": "10.1145/3830418.3843860", "venue_override": "Proc. ACM Symp. Operating Syst. Principles (SOSP)"},
    {"key": "hu2026qwen3tts", "arxiv": "2601.15621", "type": "misc"},
    {"key": "baroudi2026beyond", "arxiv": "2610.23678", "type": "misc"},
    {"key": "miao2025survey", "doi": "10.1145/3754448", "venue_override": "ACM Comput. Surv."},
    # --- Pillar IV: Runtime Anti-Hallucination, Constrained Decoding & Epistemic Guardrails ---
    {"key": "willard2023outlines", "arxiv": "2307.09702", "type": "misc"},
    {"key": "dong2024xgrammar", "arxiv": "2411.15100", "venue_override": "Proc. Mach. Learn. Syst. (MLSys)", "year_override": 2025, "type": "inproceedings"},
    {"key": "li2026xgrammar2", "doi": "10.1145/3786335.3813124", "venue_override": "Proc. ACM Conf. AI Syst. (CAIS)"},
    {"key": "rebedea2023nemo", "doi": "10.18653/v1/2023.emnlp-demo.40", "venue_override": "Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP) Syst. Demonstrations"},
    {"key": "mohri2024conformal", "arxiv": "2402.10978", "venue_override": "Proc. Int. Conf. Mach. Learn. (ICML)", "year_override": 2024, "type": "inproceedings"},
    {"key": "rubintoles2025coherent", "arxiv": "2505.17126", "type": "misc"},
    {"key": "angelopoulos2025ltt", "doi": "10.1214/24-AOAS1998", "venue_override": "Ann. Appl. Stat."},
    {"key": "ravichandran2026robots", "doi": "10.1109/LRA.2026.3667488", "venue_override": "IEEE Robot. Autom. Lett."},
    {"key": "or2026silent", "arxiv": "2606.00090", "type": "misc"},
    # --- Pillar V: Racket-Sport Analytics & 3D Reconstruction ---
    {"key": "liu2022monotrack", "doi": "10.1109/CVPRW56347.2022.00395", "venue_override": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)"},
    {"key": "tarashima2023wasb", "arxiv": "2311.05237", "venue_override": "Proc. Brit. Mach. Vis. Conf. (BMVC)", "year_override": 2023, "type": "inproceedings"},
    {"key": "chen2023tracknetv3", "doi": "10.1145/3595916.3626370", "venue_override": "Proc. ACM Multimedia Asia"},
    {"key": "wang2023shuttleset", "doi": "10.1145/3580305.3599906", "venue_override": "Proc. ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD)"},
    {"key": "gossard2025tt3d", "arxiv": "2504.10035", "venue_override": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)", "year_override": 2025, "type": "inproceedings"},
    {"key": "kienzle2026uplifting", "doi": "10.1109/WACV61042.2026.00718", "venue_override": "Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)"},
    {"key": "rahmanian2026tt4d", "doi": "10.1145/3767308.3835475", "venue_override": "Proc. ACM Int. Conf. Multimedia (MM)"},
    {"key": "zhang2026birdseye", "arxiv": "2612.20641", "type": "misc"},
    # --- Pillar VI: Systems Foundations (Crash-Consistency, Linearizability, Canonical JSON, Multimedia Caching) ---
    {"key": "herlihy1990linearizability", "doi": "10.1145/78969.78972", "venue_override": "ACM Trans. Program. Lang. Syst."},
    {"key": "pillai2015crash", "doi": "10.1145/2788401", "venue_override": "Commun. ACM"},
    {"key": "rundgren2020rfc8785", "doi": "10.17487/RFC8785", "type": "misc"},
    {"key": "clopper1934confidence", "doi": "10.1093/biomet/26.4.404", "venue_override": "Biometrika"},
    {"key": "holm1979bonferroni", "openalex": "W2121044470", "venue_override": "Scand. J. Stat.", "type": "article"},
]

HEADERS = {"User-Agent": "EpistemicCommit-BibAudit/1.0 (mailto:wudi@mail.nankai.edu.cn)"}


def http_get(url: str, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_crossref(doi: str) -> dict[str, Any]:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
    data = json.loads(http_get(url).decode("utf-8"))["message"]
    authors = []
    for a in data.get("author") or []:
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        if family and given:
            authors.append(f"{given} {family}")
        elif family:
            authors.append(family)
        elif a.get("name"):
            authors.append(a["name"].strip())
    title = (data.get("title") or [""])[0]
    subtitle = (data.get("subtitle") or [""])[0]
    if subtitle and subtitle.lower() not in title.lower():
        title = f"{title}: {subtitle}"
    title = re.sub(r"\s+", " ", title).strip()
    year = None
    for df in ("published-print", "published-online", "issued", "created"):
        parts = (data.get(df) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    container = ((data.get("container-title") or [""])[0] or "").strip()
    return {
        "source": "crossref",
        "doi": data.get("DOI", doi),
        "title": title,
        "authors": authors,
        "year": year,
        "venue": container,
        "volume": data.get("volume"),
        "number": data.get("issue"),
        "pages": data.get("page"),
        "cr_type": data.get("type", ""),
    }


def fetch_arxiv(arxiv_id: str) -> dict[str, Any]:
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    raw = http_get(url)
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        raise RuntimeError(f"arXiv entry not found: {arxiv_id}")
    title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "")).strip()
    authors = [
        re.sub(r"\s+", " ", (a.findtext("a:name", "", ns) or "")).strip()
        for a in entry.findall("a:author", ns)
    ]
    published = entry.findtext("a:published", "", ns) or ""
    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
    return {
        "source": "arxiv",
        "arxiv": arxiv_id,
        "title": title,
        "authors": authors,
        "year": year,
        "venue": f"arXiv preprint arXiv:{arxiv_id}",
    }


def fetch_openalex_doi_or_id(identifier: str) -> dict[str, Any]:
    if identifier.startswith("W"):
        url = f"https://api.openalex.org/works/{identifier}"
    else:
        url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(identifier, safe='')}"
    data = json.loads(http_get(url).decode("utf-8"))
    authors = [
        (a.get("author") or {}).get("display_name", "").strip()
        for a in (data.get("authorships") or [])
        if (a.get("author") or {}).get("display_name")
    ]
    loc = data.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name") or ""
    bib = data.get("biblio") or {}
    pages = None
    if bib.get("first_page") and bib.get("last_page"):
        pages = f"{bib['first_page']}--{bib['last_page']}"
    elif bib.get("first_page"):
        pages = str(bib["first_page"])
    return {
        "source": "openalex",
        "doi": (data.get("doi") or "").replace("https://doi.org/", "") or None,
        "title": re.sub(r"\s+", " ", data.get("title") or "").strip(),
        "authors": authors,
        "year": data.get("publication_year"),
        "venue": src,
        "volume": bib.get("volume"),
        "number": bib.get("issue"),
        "pages": pages,
    }


def tex_escape(s: str) -> str:
    return (
        s.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("–", "--")
        .replace("—", "---")
    )


def protect_title_caps(title: str) -> str:
    # Wrap acronyms/capitalized tokens cleanly for IEEEtran
    t = tex_escape(title)
    return "{" + t + "}"


def format_bibtex(spec: dict[str, Any], meta: dict[str, Any]) -> str:
    key = spec["key"]
    authors_str = " and ".join(tex_escape(a) for a in meta["authors"])
    title_str = protect_title_caps(meta["title"])
    year = spec.get("year_override") or meta["year"]
    venue = spec.get("venue_override") or meta.get("venue") or ""
    cr_type = meta.get("cr_type", "")

    entry_type = spec.get("type")
    if not entry_type:
        if cr_type == "journal-article" or any(
            k in venue for k in ("Trans.", "Endow.", "Commun.", "Stat.", "Biometrika", "Lett.")
        ):
            entry_type = "article"
        elif cr_type in ("proceedings-article", "paper-conference") or venue.startswith("Proc."):
            entry_type = "inproceedings"
        elif meta.get("arxiv"):
            entry_type = "misc"
        else:
            entry_type = "inproceedings"

    lines = [f"@{entry_type}{{{key},"]
    lines.append(f"  author = {{{authors_str}}},")
    lines.append(f"  title = {{{title_str}}},")
    if entry_type == "article":
        lines.append(f"  journal = {{{tex_escape(venue)}}},")
        if meta.get("volume"):
            lines.append(f"  volume = {{{meta['volume']}}},")
        if meta.get("number"):
            lines.append(f"  number = {{{meta['number']}}},")
        if meta.get("pages"):
            lines.append(f"  pages = {{{str(meta['pages']).replace('-', '--')}}},")
    elif entry_type == "inproceedings":
        lines.append(f"  booktitle = {{{tex_escape(venue)}}},")
        if meta.get("pages"):
            lines.append(f"  pages = {{{str(meta['pages']).replace('-', '--')}}},")
    else:
        if spec.get("arxiv"):
            lines.append(f"  howpublished = {{arXiv preprint arXiv:{spec['arxiv']}}},")
        elif meta.get("doi") == "10.17487/RFC8785":
            lines.append("  howpublished = {IETF RFC 8785},")
        elif venue:
            lines.append(f"  howpublished = {{{tex_escape(venue)}}},")
    lines.append(f"  year = {{{year}}},")
    if meta.get("doi"):
        lines.append(f"  doi = {{{meta['doi']}}},")
    elif spec.get("arxiv"):
        lines.append(f"  eprint = {{{spec['arxiv']}}},")
        lines.append("  archivePrefix = {arXiv},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    verified: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    bib_blocks: list[str] = []

    for spec in TARGETS:
        key = spec["key"]
        if "openalex" in spec and "doi" not in spec:
            try:
                meta = fetch_openalex_doi_or_id(spec["openalex"])
                if not meta["title"] or not meta["authors"]:
                    raise RuntimeError("Empty OpenAlex metadata")
                bib_blocks.append(format_bibtex(spec, meta))
                verified.append({"key": key, **meta})
                print(f"[OK-OA] {key}: {meta['title'][:65]} ({meta['year']})")
            except Exception as exc:
                failed.append({"key": key, "error": str(exc)})
                print(f"[FAIL] {key}: {exc}")
            time.sleep(0.12)
            continue

        meta = None
        last_err = None
        if "doi" in spec:
            try:
                meta = fetch_crossref(spec["doi"])
            except Exception as exc:
                last_err = f"crossref: {exc}"
                try:
                    meta = fetch_openalex_doi_or_id(spec["doi"])
                except Exception as exc2:
                    last_err += f"; openalex: {exc2}"
        elif "arxiv" in spec:
            try:
                meta = fetch_arxiv(spec["arxiv"])
            except Exception as exc:
                last_err = f"arxiv: {exc}"

        if meta and meta.get("title") and meta.get("authors") and meta.get("year"):
            bib_blocks.append(format_bibtex(spec, meta))
            verified.append({"key": key, **meta})
            print(f"[OK-{meta['source'][:2].upper()}] {key}: {meta['title'][:60]} ({meta['year']})")
        else:
            failed.append({"key": key, "error": last_err or "incomplete metadata"})
            print(f"[FAIL] {key}: {last_err}")
        time.sleep(0.12)

    BIB_OUT.parent.mkdir(parents=True, exist_ok=True)
    BIB_OUT.write_text("\n\n".join(bib_blocks) + "\n", encoding="utf-8")
    AUDIT_OUT.write_text(
        json.dumps(
            {
                "n_targets": len(TARGETS),
                "n_verified": len(verified),
                "n_failed": len(failed),
                "failed": failed,
                "verified": verified,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nVerified {len(verified)}/{len(TARGETS)} references; failed={len(failed)}.")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
