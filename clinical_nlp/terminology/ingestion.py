"""Local ICD-10 and RxNorm terminology ingestion."""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


ICD10 = "icd10"
RXNORM = "rxnorm"
SUPPORTED_TERMINOLOGIES = (ICD10, RXNORM)
KIND_ORDER = {"preferred": 0, "synonym": 1, "alias": 2}


class TerminologyError(ValueError):
    """Raised when a local terminology resource is malformed."""


@dataclass(frozen=True)
class Alias:
    text: str
    provenance: str


@dataclass(frozen=True)
class TerminologyTerm:
    terminology: str
    code: str
    preferred_name: str
    synonyms: tuple[str, ...]
    aliases: tuple[Alias, ...]
    source: str
    version: str

    def names(self) -> tuple[tuple[str, str, str], ...]:
        rows = [("preferred", self.preferred_name, self.source)]
        rows.extend(("synonym", synonym, self.source) for synonym in self.synonyms)
        rows.extend(("alias", alias.text, alias.provenance) for alias in self.aliases)
        return tuple(rows)


@dataclass(frozen=True)
class IndexedName:
    terminology: str
    code: str
    text: str
    normalized_text: str
    kind: str
    provenance: str


@dataclass(frozen=True)
class TerminologyIndex:
    terminology: str
    terms_by_code: dict[str, TerminologyTerm]
    entries_by_normalized_text: dict[str, tuple[IndexedName, ...]]

    @property
    def term_count(self) -> int:
        return len(self.terms_by_code)

    @property
    def entry_count(self) -> int:
        return sum(len(entries) for entries in self.entries_by_normalized_text.values())

    def lookup(self, text: str) -> tuple[IndexedName, ...]:
        key = normalize_term_text(text)
        return self.entries_by_normalized_text.get(key, ())

    def to_manifest(self) -> dict[str, object]:
        sources = sorted({term.source for term in self.terms_by_code.values()})
        versions = sorted({term.version for term in self.terms_by_code.values()})
        alias_count = sum(len(term.aliases) for term in self.terms_by_code.values())
        alias_provenance = sorted(
            {
                alias.provenance
                for term in self.terms_by_code.values()
                for alias in term.aliases
            }
        )
        return {
            "terminology": self.terminology,
            "term_count": self.term_count,
            "entry_count": self.entry_count,
            "alias_count": alias_count,
            "alias_provenance": alias_provenance,
            "sources": sources,
            "versions": versions,
            "network_required": False,
        }


def build_default_terminology_indexes(
    root: str | Path = "data/terminology/minimal",
) -> dict[str, TerminologyIndex]:
    """Build separate ICD-10 and RxNorm indexes from local resource files."""

    root_path = Path(root)
    aliases_path = root_path / "aliases.tsv"
    return {
        ICD10: build_terminology_index(
            load_terminology(
                ICD10,
                root_path / "icd10_terms.tsv",
                aliases_path=aliases_path,
            )
        ),
        RXNORM: build_terminology_index(
            load_terminology(
                RXNORM,
                root_path / "rxnorm_terms.tsv",
                aliases_path=aliases_path,
            )
        ),
    }


def load_terminology(
    terminology: str,
    terms_path: str | Path,
    *,
    aliases_path: str | Path | None = None,
) -> tuple[TerminologyTerm, ...]:
    """Load local terminology TSV rows with optional Vietnamese aliases."""

    _require_supported_terminology(terminology)
    alias_map = _read_aliases(terminology, aliases_path)
    terms: list[TerminologyTerm] = []
    seen_codes: set[str] = set()

    for row_number, row in _read_tsv(terms_path):
        code = _required_value(row, "code", terms_path, row_number)
        preferred_name = _required_value(row, "preferred_name", terms_path, row_number)
        source = _required_value(row, "source", terms_path, row_number)
        version = _required_value(row, "version", terms_path, row_number)
        if code in seen_codes:
            raise TerminologyError(f"{terms_path}:{row_number}: duplicate code {code}")
        seen_codes.add(code)
        terms.append(
            TerminologyTerm(
                terminology=terminology,
                code=code,
                preferred_name=preferred_name,
                synonyms=_split_multi_value(row.get("synonyms", "")),
                aliases=tuple(sorted(alias_map.get(code, ()), key=lambda alias: alias.text)),
                source=source,
                version=version,
            )
        )

    unknown_alias_codes = sorted(set(alias_map) - seen_codes)
    if unknown_alias_codes:
        raise TerminologyError(
            f"{aliases_path}: alias code(s) not present in {terms_path}: {unknown_alias_codes}"
        )

    return tuple(sorted(terms, key=lambda term: term.code))


def build_terminology_index(terms: Sequence[TerminologyTerm]) -> TerminologyIndex:
    """Build a deterministic exact-match index for one terminology."""

    if not terms:
        raise TerminologyError("terminology index requires at least one term")

    terminology = terms[0].terminology
    _require_supported_terminology(terminology)
    if any(term.terminology != terminology for term in terms):
        raise TerminologyError("cannot mix ICD-10 and RxNorm terms in one index")

    terms_by_code = {term.code: term for term in sorted(terms, key=lambda item: item.code)}
    entries: dict[str, list[IndexedName]] = {}
    for term in terms_by_code.values():
        for kind, text, provenance in term.names():
            normalized_text = normalize_term_text(text)
            if not normalized_text:
                continue
            entries.setdefault(normalized_text, []).append(
                IndexedName(
                    terminology=term.terminology,
                    code=term.code,
                    text=text,
                    normalized_text=normalized_text,
                    kind=kind,
                    provenance=provenance,
                )
            )

    deterministic_entries = {
        key: tuple(
            sorted(
                value,
                key=lambda entry: (entry.code, KIND_ORDER[entry.kind], entry.text),
            )
        )
        for key, value in sorted(entries.items())
    }
    return TerminologyIndex(
        terminology=terminology,
        terms_by_code=terms_by_code,
        entries_by_normalized_text=deterministic_entries,
    )


def normalize_term_text(text: str) -> str:
    """Normalize terminology lookup text without changing raw output offsets."""

    folded = unicodedata.normalize("NFD", text.casefold())
    asciiish = "".join(char for char in folded if unicodedata.category(char) != "Mn")
    asciiish = asciiish.replace("đ", "d").replace("Đ", "d")
    asciiish = re.sub(r"[-–—_/]+", " ", asciiish)
    asciiish = re.sub(r"[()]+", " ", asciiish)
    return re.sub(r"\s+", " ", asciiish).strip()


def _read_aliases(
    terminology: str,
    aliases_path: str | Path | None,
) -> dict[str, tuple[Alias, ...]]:
    if aliases_path is None:
        return {}

    aliases: dict[str, list[Alias]] = {}
    seen_aliases: set[tuple[str, str, str, str]] = set()
    for row_number, row in _read_tsv(aliases_path):
        row_terminology = _required_value(row, "terminology", aliases_path, row_number)
        _require_supported_terminology(row_terminology)
        if row_terminology != terminology:
            continue
        code = _required_value(row, "code", aliases_path, row_number)
        alias = _required_value(row, "alias", aliases_path, row_number)
        provenance = _required_value(row, "provenance", aliases_path, row_number)
        alias_key = (row_terminology, code, alias, provenance)
        if alias_key in seen_aliases:
            raise TerminologyError(
                f"{aliases_path}:{row_number}: duplicate alias for {row_terminology} {code}: {alias}"
            )
        seen_aliases.add(alias_key)
        aliases.setdefault(code, []).append(Alias(text=alias, provenance=provenance))

    return {
        code: tuple(sorted(values, key=lambda alias: (alias.text, alias.provenance)))
        for code, values in aliases.items()
    }


def _read_tsv(path: str | Path) -> Iterable[tuple[int, dict[str, str]]]:
    resource_path = Path(path)
    if not resource_path.exists():
        raise TerminologyError(f"{resource_path}: file does not exist")

    with resource_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise TerminologyError(f"{resource_path}: missing TSV header")
        for row_number, row in enumerate(reader, start=2):
            yield row_number, {key: value.strip() for key, value in row.items()}


def _required_value(
    row: dict[str, str],
    field: str,
    path: str | Path,
    row_number: int,
) -> str:
    value = row.get(field, "")
    if not value:
        raise TerminologyError(f"{path}:{row_number}: missing required field {field}")
    return value


def _split_multi_value(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def _require_supported_terminology(terminology: str) -> None:
    if terminology not in SUPPORTED_TERMINOLOGIES:
        raise TerminologyError(
            f"unsupported terminology {terminology!r}; expected one of {SUPPORTED_TERMINOLOGIES}"
        )
