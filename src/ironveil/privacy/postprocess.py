"""Deterministic Layer 2 Neural NER post-processing guardrails."""

from __future__ import annotations

import re
from dataclasses import replace

from ironveil.privacy.primitives import DetectedSpan, resolve_overlaps, spans_overlap

_TOKEN_PATTERN = re.compile(r"[a-z]+", re.IGNORECASE)
_ALNUM_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_DIGIT_PATTERN = re.compile(r"\d")

_HONORIFIC_TOKENS: frozenset[str] = frozenset(
    {
        "pak",
        "bapak",
        "bpk",
        "bu",
        "ibu",
        "sdr",
        "sdri",
        "saudara",
        "saudari",
        "mas",
        "mbak",
        "mba",
        "kak",
        "kakak",
        "bang",
        "abang",
        "om",
        "tante",
        "dr",
        "drg",
        "prof",
        "ir",
        "drs",
        "dra",
        "h",
        "hj",
        "kh",
        "tn",
        "tuan",
        "ny",
        "nyonya",
        "nn",
        "nona",
        "mr",
        "mrs",
        "ms",
        "miss",
        "yth",
        "alm",
        "almarhum",
        "almarhumah",
    }
)

_GENERIC_ROLE_TOKENS: frozenset[str] = frozenset(
    {
        "nasabah",
        "pemohon",
        "karyawan",
        "karyawati",
        "pegawai",
        "pekerja",
        "buruh",
        "kurir",
        "satpam",
        "sekuriti",
        "security",
        "resepsionis",
        "receptionist",
        "pic",
        "peserta",
        "kandidat",
        "pelamar",
        "pendaftar",
        "koordinator",
        "penanggung",
        "jawab",
        "admin",
        "administrator",
        "staff",
        "staf",
        "pelanggan",
        "pengguna",
        "user",
        "customer",
        "klien",
        "client",
        "konsumen",
        "pembeli",
        "penjual",
        "pengirim",
        "penerima",
        "pemilik",
        "penghuni",
        "penyewa",
        "tamu",
        "pengunjung",
        "operator",
        "teller",
        "kasir",
        "petugas",
        "manajer",
        "manager",
        "direktur",
        "director",
        "supervisor",
        "spv",
        "kepala",
        "ketua",
        "wakil",
        "pimpinan",
        "atasan",
        "bawahan",
        "anggota",
        "team",
        "panitia",
        "driver",
        "sopir",
        "supir",
        "pengemudi",
        "teknisi",
        "mekanik",
        "montir",
        "dokter",
        "perawat",
        "bidan",
        "apoteker",
        "pasien",
        "mahasiswa",
        "mahasiswi",
        "dosen",
        "guru",
        "pengajar",
        "siswa",
        "siswi",
        "murid",
        "pelajar",
        "vendor",
        "supplier",
        "pemasok",
        "mitra",
        "partner",
        "agen",
        "agent",
        "sales",
        "marketing",
        "akuntan",
        "auditor",
        "sekretaris",
        "bendahara",
        "konsultan",
        "analis",
        "engineer",
        "developer",
        "programmer",
        "desainer",
        "designer",
        "pramuniaga",
        "pramusaji",
        "pelayan",
        "tukang",
        "penjaga",
        "pengawas",
        "pengurus",
        "pembina",
        "komisaris",
        "perwakilan",
        "saksi",
        "ahli",
        "waris",
        "pemenang",
        "pihak",
        "rekan",
        "kolega",
        "teman",
        "keluarga",
        "orang",
        "warga",
        "masyarakat",
        "penduduk",
        "publik",
        "hrd",
        "cs",
        "ob",
        "ceo",
        "cfo",
        "cto",
        "coo",
        "vp",
        "gm",
        "lead",
        "leader",
        "head",
        "officer",
        "specialist",
        "assistant",
        "asisten",
        "intern",
        "magang",
        "freelancer",
        "kontraktor",
        "subkontraktor",
        "ekspedisi",
    }
)

_ROLE_MODIFIER_TOKENS: frozenset[str] = frozenset(
    {
        "seluruh",
        "semua",
        "para",
        "setiap",
        "tiap",
        "tetap",
        "kontrak",
        "harian",
        "lepas",
        "terpilih",
        "aktif",
        "nonaktif",
        "senior",
        "junior",
        "gudang",
        "logistik",
        "kantor",
        "cabang",
        "pusat",
        "rumah",
        "toko",
        "pabrik",
        "lapangan",
        "operasional",
        "layanan",
        "pelayanan",
        "keamanan",
        "kebersihan",
        "pengiriman",
        "pengadaan",
        "keuangan",
        "penjualan",
        "pemasaran",
        "produksi",
        "distribusi",
        "administrasi",
        "teknis",
        "informasi",
        "umum",
        "khusus",
        "internal",
        "eksternal",
        "terkait",
        "bersangkutan",
        "bagian",
        "divisi",
        "unit",
        "bidang",
        "seksi",
        "shift",
        "piket",
        "jaga",
        "kerja",
        "proyek",
        "acara",
        "kegiatan",
        "kelas",
        "sekolah",
        "kampus",
        "daerah",
        "wilayah",
        "area",
        "zona",
        "loket",
        "front",
        "office",
        "desk",
        "support",
        "service",
        "center",
        "call",
        "sy",
        "saya",
        "aku",
        "anda",
        "kamu",
        "kami",
        "kita",
        "mereka",
        "beliau",
        "dia",
        "ia",
        "yang",
        "yg",
        "dan",
        "atau",
        "serta",
        "di",
        "ke",
        "dari",
        "untuk",
        "bagi",
        "kepada",
        "kpd",
        "oleh",
        "dengan",
        "dgn",
        "pada",
        "dalam",
        "sebagai",
        "sbg",
        "atas",
        "bawah",
        "depan",
        "belakang",
        "itu",
        "ini",
        "tersebut",
        "tsb",
        "lain",
        "lainnya",
        "masing",
    }
)

_NON_PERSON_TOKENS: frozenset[str] = (
    _HONORIFIC_TOKENS | _GENERIC_ROLE_TOKENS | _ROLE_MODIFIER_TOKENS
)

_SDR_I_PATTERN = re.compile(r"\bsdr/i\b", re.IGNORECASE)

_INSTITUTION_MARKER = (
    r"(?:"
    r"rumah[ \t]+sakit(?:[ \t]+(?:umum(?:[ \t]+daerah)?|jiwa|khusus|mata|ibu[ \t]+dan[ \t]+anak))?"
    r"|rsud|rsup|rsia|rsu|rs(?:[ \t]+(?:umum|jiwa|khusus|mata))?"
    r"|puskesmas|klinik"
    r"|universitas(?:[ \t]+(?:negeri|islam|kristen|katolik|muhammadiyah))?"
    r"|univ|institut|politeknik|akademi"
    r"|sekolah(?:[ \t]+(?:dasar|menengah(?:[ \t]+(?:pertama|atas|kejuruan))?))?"
    r"|sdn|smpn|sman|smkn|(?:sd|smp|sma|smk)[ \t]+negeri"
    r"|bandar[ \t]+udara(?:[ \t]+internasional)?|bandara(?:[ \t]+internasional)?"
    r"|stasiun(?:[ \t]+(?:kereta[ \t]+api|ka|mrt|lrt|krl))?"
    r"|pelabuhan(?:[ \t]+(?:laut|udara))?|terminal(?:[ \t]+bus)?"
    r"|stadion|taman(?:[ \t]+(?:makam[ \t]+pahlawan|kota))?|museum"
    r"|masjid(?:[ \t]+(?:agung|raya|besar|jami))?|gereja|monumen"
    r")"
)

_PRECEDING_INSTITUTION_PATTERN = re.compile(
    rf"(?<!\w){_INSTITUTION_MARKER}\.?[ \t]+$",
    re.IGNORECASE,
)
_LEADING_INSTITUTION_PATTERN = re.compile(
    rf"^{_INSTITUTION_MARKER}\.?(?:[ \t]+|$)",
    re.IGNORECASE,
)


_STRONG_ADDRESS_MARKERS: frozenset[str] = frozenset(
    {
        "jl",
        "jln",
        "jalan",
        "gg",
        "gang",
        "lorong",
        "lr",
        "lrg",
        "boulevard",
        "blvd",
        "perumahan",
        "perum",
        "cluster",
        "klaster",
        "komplek",
        "kompleks",
        "komp",
        "apartemen",
        "apt",
        "rusun",
        "rusunawa",
        "rusunami",
        "residence",
        "regency",
        "townhouse",
        "griya",
        "puri",
        "graha",
        "wisma",
        "villa",
        "vila",
        "asrama",
        "kost",
        "kosan",
        "kontrakan",
        "kel",
        "kelurahan",
        "kec",
        "kecamatan",
        "desa",
        "dusun",
        "dsn",
        "kampung",
        "kp",
        "kpg",
        "lingkungan",
        "banjar",
        "nagari",
        "gampong",
        "dukuh",
    }
)

_IDENTIFIER_ADDRESS_MARKERS: frozenset[str] = frozenset(
    {
        "blok",
        "block",
        "no",
        "nomor",
        "rt",
        "rw",
        "unit",
        "tower",
        "menara",
        "gedung",
        "lt",
        "lantai",
        "kav",
        "kavling",
        "lot",
        "persil",
        "suite",
        "kamar",
        "kmr",
        "kodepos",
    }
)

_KODE_POS_PATTERN = re.compile(r"\bkode[ \t]+pos\b", re.IGNORECASE)

_ADDRESS_GAP_CONNECTOR = (
    r"(?:no\.?|nomor|blok|block|rt\.?|rw\.?|kel\.?|kelurahan|kec\.?|kecamatan"
    r"|kab\.?|kabupaten|unit|tower|menara|gedung|lt\.?|lantai|kav\.?|kavling"
    r"|kode[ \t]+pos|kodepos)"
)
_ADDRESS_MERGE_GAP_PATTERN = re.compile(
    rf"^[ \t,/\-]*(?:{_ADDRESS_GAP_CONNECTOR}[ \t,/\-:]*)*$",
    re.IGNORECASE,
)
_ABBREV_END_PATTERN = re.compile(
    r"(?<!\w)(?:jl|jln|gg|apt|perum|komp|no|kel|kec|kab|kp|lt|kav|rt|rw)$",
    re.IGNORECASE,
)
_MIN_NON_ADDRESS_NUMERIC_DIGITS = 6

_ADDRESS_PREFIX_PATTERN = re.compile(
    r"(?<!\w)(?:perumahan|perum\.?|cluster|klaster|kompleks?|komp\.?"
    r"|apartemen|apt\.?|rusun(?:awa|ami)?|jalan|jl\.?|jln\.?|gang|gg\.?)(?=[ \t])",
    re.IGNORECASE,
)
_LEADING_ADDRESS_PREFIX_PATTERN = re.compile(
    r"^(?:perumahan|perum\.?|cluster|klaster|kompleks?|komp\.?"
    r"|apartemen|apt\.?|rusun(?:awa|ami)?|jalan|jl\.?|jln\.?|gang|gg\.?)(?=[ \t])",
    re.IGNORECASE,
)
_LEFT_EXPAND_HARD_BREAK_PATTERN = re.compile(r"[,\n\r;:!?()\[\]\"']")
_SENTENCE_PERIOD_PATTERN = re.compile(r"([a-z0-9]+)\.(?=[ \t]|$)", re.IGNORECASE)
_ALLOWED_ADDRESS_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "jl",
        "jln",
        "gg",
        "apt",
        "perum",
        "komp",
        "no",
        "blok",
        "kel",
        "kec",
        "kab",
        "kp",
        "lt",
        "kav",
        "rt",
        "rw",
        "dr",
        "drs",
        "ir",
        "prof",
        "hj",
        "kh",
        "st",
        "jend",
        "letjend",
        "mayjend",
        "brigjend",
        "kol",
        "kapt",
    }
)
_LEFT_EXPAND_STOPWORDS: frozenset[str] = frozenset(
    {
        "di",
        "ke",
        "dari",
        "alamat",
        "domisili",
        "lokasi",
        "tempat",
        "tinggal",
        "rumah",
        "kirim",
        "pengiriman",
        "tujuan",
        "asal",
        "yang",
        "yg",
        "ini",
        "itu",
        "tersebut",
        "tsb",
        "adalah",
        "ialah",
        "sedang",
        "akan",
        "sudah",
        "telah",
        "belum",
        "pernah",
        "masih",
        "bisa",
        "dapat",
        "harus",
        "tidak",
        "bukan",
        "untuk",
        "bagi",
        "kepada",
        "kpd",
        "dengan",
        "dgn",
        "pada",
        "dalam",
        "oleh",
        "sebagai",
        "sbg",
        "dan",
        "atau",
        "serta",
        "maupun",
        "lalu",
        "kemudian",
        "tetapi",
        "tapi",
        "namun",
        "karena",
        "sebab",
        "jika",
        "kalau",
        "bila",
        "saat",
        "ketika",
        "hubungi",
        "kantor",
        "cabang",
        "pusat",
        "gudang",
        "saya",
        "aku",
        "anda",
        "kamu",
        "kami",
        "kita",
        "mereka",
        "beliau",
        "dia",
        "ia",
        "atas",
        "nama",
        "tambahan",
        "menuju",
        "via",
        "melalui",
        "dekat",
        "sekitar",
        "depan",
        "belakang",
        "samping",
        "seberang",
        "milik",
        "lama",
        "baru",
        "dijual",
        "disewa",
        "disewakan",
    }
)
_LEFT_EXPAND_MAX_WINDOW = 80
_LEFT_EXPAND_MAX_INTERMEDIATE_TOKENS = 7


def _has_sentence_period(segment: str) -> bool:
    for match in _SENTENCE_PERIOD_PATTERN.finditer(segment):
        token = match.group(1).lower()
        if len(token) == 1 and token.isalpha():
            continue
        if token not in _ALLOWED_ADDRESS_ABBREVIATIONS:
            return True
    return False


def _is_valid_left_expansion_between(between: str) -> bool:
    if _LEFT_EXPAND_HARD_BREAK_PATTERN.search(between):
        return False
    if _has_sentence_period(between):
        return False
    alnum_tokens = _ALNUM_TOKEN_PATTERN.findall(between.lower())
    if len(alnum_tokens) > _LEFT_EXPAND_MAX_INTERMEDIATE_TOKENS:
        return False
    alpha_tokens = _TOKEN_PATTERN.findall(between.lower())
    return not any(token in _LEFT_EXPAND_STOPWORDS for token in alpha_tokens)


def _left_expand_address_spans(
    text: str,
    address_spans: list[DetectedSpan],
) -> list[DetectedSpan]:
    if not address_spans:
        return []

    expanded: list[DetectedSpan] = []
    min_start = 0
    for span in sorted(address_spans, key=lambda s: (s.start, -s.end)):
        if _LEADING_ADDRESS_PREFIX_PATTERN.match(span.text.lstrip()):
            expanded.append(span)
            min_start = max(min_start, span.end)
            continue

        window_start = max(min_start, span.start - _LEFT_EXPAND_MAX_WINDOW)
        new_start = span.start

        matches = list(_ADDRESS_PREFIX_PATTERN.finditer(text, window_start, span.start))
        for match in reversed(matches):
            between = text[match.end() : span.start]
            if _is_valid_left_expansion_between(between):
                new_start = match.start()
                break

        if new_start < span.start:
            updated = replace(span, start=new_start, text=text[new_start : span.end])
            expanded.append(updated)
            min_start = max(min_start, updated.end)
        else:
            expanded.append(span)
            min_start = max(min_start, span.end)
    return expanded


def _extract_normalized_tokens(text: str) -> list[str]:
    normalized = _SDR_I_PATTERN.sub("sdr sdri", text.lower())
    return _TOKEN_PATTERN.findall(normalized)


def _is_institution_person_false_positive(text: str, span: DetectedSpan) -> bool:
    if _LEADING_INSTITUTION_PATTERN.match(span.text.lstrip()):
        return True
    prefix = text[: span.start]
    return bool(_PRECEDING_INSTITUTION_PATTERN.search(prefix))


def _is_suppressed_person_span(text: str, span: DetectedSpan) -> bool:
    tokens = _extract_normalized_tokens(span.text)
    if not tokens:
        return True
    if all(token in _NON_PERSON_TOKENS for token in tokens):
        return True
    return _is_institution_person_false_positive(text, span)


def _is_long_numeric_id_span(span: DetectedSpan) -> bool:
    if _TOKEN_PATTERN.search(span.text):
        return False
    return len(_DIGIT_PATTERN.findall(span.text)) >= _MIN_NON_ADDRESS_NUMERIC_DIGITS


def _can_merge_address_gap(prev_text: str, gap: str) -> bool:
    if gap.startswith(".") and _ABBREV_END_PATTERN.search(prev_text):
        gap = gap[1:]
    return bool(_ADDRESS_MERGE_GAP_PATTERN.fullmatch(gap))


def _merge_adjacent_address_spans(
    text: str,
    address_spans: list[DetectedSpan],
) -> list[DetectedSpan]:
    if len(address_spans) < 2:
        return list(address_spans)

    ordered = sorted(address_spans, key=lambda s: (s.start, -s.end))
    merged: list[DetectedSpan] = [ordered[0]]
    for curr in ordered[1:]:
        prev = merged[-1]
        if curr.start <= prev.end or _can_merge_address_gap(prev.text, text[prev.end : curr.start]):
            new_end = max(prev.end, curr.end)
            merged[-1] = replace(
                prev,
                end=new_end,
                score=max(prev.score, curr.score),
                text=text[prev.start : new_end],
            )
        else:
            merged.append(curr)
    return merged


def _has_specific_address_context(span_text: str) -> bool:
    alpha_tokens = _TOKEN_PATTERN.findall(span_text.lower())
    if not alpha_tokens:
        return False
    alnum_tokens = _ALNUM_TOKEN_PATTERN.findall(span_text.lower())
    if len(alnum_tokens) < 2:
        return False

    token_set = set(alpha_tokens)
    if token_set & _STRONG_ADDRESS_MARKERS:
        return True

    has_digit = bool(_DIGIT_PATTERN.search(span_text))
    return has_digit and (
        bool(token_set & _IDENTIFIER_ADDRESS_MARKERS) or bool(_KODE_POS_PATTERN.search(span_text))
    )


def _is_suppressed_address_span(span: DetectedSpan) -> bool:
    return not _has_specific_address_context(span.text)


def postprocess_neural_spans(text: str, spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Apply deterministic Layer 2 PERSON/ADDRESS guardrails and resolve span overlaps."""
    if not spans:
        return []

    other_spans: list[DetectedSpan] = []
    address_spans: list[DetectedSpan] = []
    for span in spans:
        if span.entity_type == "PERSON":
            if _is_suppressed_person_span(text, span):
                continue
            other_spans.append(span)
        elif span.entity_type == "ADDRESS":
            if _is_long_numeric_id_span(span):
                continue
            address_spans.append(span)
        else:
            other_spans.append(span)

    merged_addresses = _merge_adjacent_address_spans(text, address_spans)
    expanded_addresses = _left_expand_address_spans(text, merged_addresses)
    kept_addresses = [span for span in expanded_addresses if not _is_suppressed_address_span(span)]

    filtered_other = [
        span
        for span in other_spans
        if not (
            span.entity_type == "PERSON"
            and any(spans_overlap(span, addr) for addr in kept_addresses)
        )
    ]

    return resolve_overlaps([*filtered_other, *kept_addresses])
