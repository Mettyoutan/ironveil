"""Deterministic Layer 2 Neural NER post-processing guardrails."""

from __future__ import annotations

import re

from ironveil.privacy.primitives import DetectedSpan

_TOKEN_PATTERN = re.compile(r"[a-z]+", re.IGNORECASE)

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
        "tim",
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
        "dewan",
        "perwakilan",
        "kuasa",
        "saksi",
        "wali",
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
        "baru",
        "lama",
        "aktif",
        "nonaktif",
        "resmi",
        "utama",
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


def postprocess_neural_spans(text: str, spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Filter and normalize Layer 2 Neural NER spans before final overlap resolution."""
    if not spans:
        return []

    filtered: list[DetectedSpan] = []
    for span in spans:
        if span.entity_type == "PERSON" and _is_suppressed_person_span(text, span):
            continue
        filtered.append(span)
    return filtered
