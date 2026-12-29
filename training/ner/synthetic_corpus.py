"""Deterministic synthetic Indonesian + code-switched NER corpus for Track B.2.

Generates leak-free PERSON, ADDRESS, mixed (including synthetic Layer 1 IDs labeled O),
and hard-negative (zero PERSON/ADDRESS) examples across Indonesian enterprise, banking,
KYC, logistics, HR, healthcare, and customer-support scenarios.
"""

from __future__ import annotations

import random

from training.ner.schema import (
    NerCategory,
    NerEntityType,
    NerLanguage,
    NerSample,
    NerSpan,
    validate_ner_spans,
)

# Synthetic Indonesian + international name pools (deliberately disjoint from frozen benchmarks)
_ID_FIRST_NAMES: tuple[str, ...] = (
    "Arif",
    "Bagas",
    "Cahya",
    "Damar",
    "Erlangga",
    "Farhan",
    "Galih",
    "Hendra",
    "Ilham",
    "Jaka",
    "Kurnia",
    "Lukman",
    "Mahendra",
    "Nugroho",
    "Oktavian",
    "Prasetyo",
    "Qori",
    "Rasyid",
    "Satria",
    "Taufik",
    "Umar",
    "Vino",
    "Wahyudi",
    "Yusuf",
    "Zaki",
    "Ayu",
    "Bella",
    "Citra",
    "Dinda",
    "Endah",
    "Fitria",
    "Gita",
    "Hani",
    "Intan",
    "Kartika",
    "Laras",
    "Melati",
    "Nadia",
    "Oktaviani",
    "Puspita",
    "Rania",
    "Salsabila",
    "Tiara",
    "Utami",
    "Vania",
    "Widya",
    "Yuliana",
    "Zahra",
)

_ID_LAST_NAMES: tuple[str, ...] = (
    "Adriansyah",
    "Budiman",
    "Cahyono",
    "Darmawan",
    "Effendi",
    "Firmansyah",
    "Gunawan",
    "Halim",
    "Irawan",
    "Jatmiko",
    "Kurniawan",
    "Lesmana",
    "Maulana",
    "Nugraha",
    "Oktora",
    "Permana",
    "Rachman",
    "Saputra",
    "Tanjung",
    "Utomo",
    "Wibisono",
    "Yulianto",
    "Zulkarnain",
    "Anggraini",
    "Febrianti",
    "Handayani",
    "Kusuma",
    "Maharani",
    "Novita",
    "Pramesti",
    "Rahmawati",
    "Setyowati",
    "Wulandari",
    "Purnama",
    "Hidayat",
    "Mulyadi",
    "Syahputra",
    "Simanjuntak",
    "Nasution",
    "Hutabarat",
)

_EN_NAMES: tuple[str, ...] = (
    "Daniel Carter",
    "Rachel Bennett",
    "Marcus Holloway",
    "Hannah Brooks",
    "Oliver Grant",
    "Sophia Jenkins",
    "Nathan Reed",
    "Claire Morales",
    "Ethan Wallace",
    "Grace Kim",
    "Lucas Meyer",
    "Emily Dawson",
    "Liam Chen",
    "Chloe Foster",
    "Samuel Patel",
    "Natalie Price",
)

_HONORIFICS: tuple[str, ...] = (
    "",
    "Bapak ",
    "Ibu ",
    "Pak ",
    "Bu ",
    "Sdr. ",
    "Sdri. ",
    "dr. ",
    "Ir. ",
    "H. ",
    "Mr. ",
    "Ms. ",
)

_STREET_NAMES: tuple[str, ...] = (
    "Kenanga",
    "Flamboyan",
    "Cendana",
    "Bougenville",
    "Anggrek Bulan",
    "Kamboja",
    "Teratai",
    "Mawar Merah",
    "Dahlia",
    "Seruni",
    "Cempaka Putih",
    "Matraman Raya",
    "Kalimalang",
    "Margonda Raya",
    "Pajajaran",
    "Dago Pakar",
    "Buah Batu",
    "Setiabudi",
    "Darmokali",
    "Basuki Rahmat",
    "Pemuda",
    "Pandanaran",
    "Kaliurang",
    "Gejayan",
    "Gajah Mada",
    "Imam Bonjol",
    "Teuku Umar",
    "Cut Nyak Dien",
    "Sisingamangaraja",
    "A. Yani",
    "Raya Serpong",
    "Bintaro Utama",
)

_COMPLEX_NAMES: tuple[str, ...] = (
    "Taman Asri",
    "Griya Harmoni",
    "Pesona Indah",
    "Bukit Permai",
    "Cipta Mandiri",
    "Surya Kencana",
    "Graha Sejahtera",
    "Bumi Sentosa",
    "Puri Lestari",
    "Vila Melati Mas",
    "Green Lake View",
    "Grand Wisata",
)

_KELURAHAN_KECAMATAN: tuple[tuple[str, str, str, str], ...] = (
    ("Kel. Cempaka Baru", "Kec. Kemayoran", "Jakarta Pusat", "10640"),
    ("Kel. Tebet Timur", "Kec. Tebet", "Jakarta Selatan", "12820"),
    ("Kel. Pondok Bambu", "Kec. Duren Sawit", "Jakarta Timur", "13430"),
    ("Kel. Duri Kepa", "Kec. Kebon Jeruk", "Jakarta Barat", "11510"),
    ("Kel. Sunter Agung", "Kec. Tanjung Priok", "Jakarta Utara", "14350"),
    ("Kel. Sukajadi", "Kec. Sukajadi", "Bandung", "40162"),
    ("Kel. Antapani Wetan", "Kec. Antapani", "Bandung", "40291"),
    ("Kel. Gubeng", "Kec. Gubeng", "Surabaya", "60281"),
    ("Kel. Wonokromo", "Kec. Wonokromo", "Surabaya", "60243"),
    ("Kel. Banyumanik", "Kec. Banyumanik", "Semarang", "50264"),
    ("Kel. Caturtunggal", "Kec. Depok", "Sleman, DI Yogyakarta", "55281"),
    ("Kel. Kesawan", "Kec. Medan Barat", "Medan", "20111"),
    ("Kel. Panakkukang", "Kec. Panakkukang", "Makassar", "90231"),
    ("Kel. Renon", "Kec. Denpasar Selatan", "Denpasar", "80235"),
    ("Kel. Pondok Aren", "Kec. Pondok Aren", "Tangerang Selatan", "15224"),
    ("Kel. Jatiwarna", "Kec. Pondok Melati", "Bekasi", "17415"),
    ("Kel. Beji Timur", "Kec. Beji", "Depok", "16422"),
    ("Kel. Tegal Gundil", "Kec. Bogor Utara", "Bogor", "16152"),
)

_EN_ADDRESSES: tuple[str, ...] = (
    "420 Maple Grove Avenue, Suite 310, Austin, TX 78701",
    "88 Harbour View Road, Level 14, Singapore 048619",
    "1502 Pinecrest Drive, Apt 4B, Seattle, WA 98101",
    "74 Kensington High Street, Flat 6, London W8 4SG",
    "290 Orchard Boulevard, Unit 09-12, Singapore 248645",
    "615 Market Plaza, Floor 8, San Francisco, CA 94105",
    "19 Collins Square, Tower 2, Melbourne VIC 3008",
    "310 Bayfront Parkway, Suite 504, Toronto ON M5J 2T3",
)

# Synthetic Layer 1 IDs (never real; intentionally labeled O so Layer 2 ignores them)
_SYNTHETIC_NIKS: tuple[str, ...] = (
    "3171041205920003",
    "3273082409880005",
    "3578111903960002",
    "3374020701910004",
    "3674051511940001",
)
_SYNTHETIC_PHONES: tuple[str, ...] = (
    "0812-3400-9811",
    "0857-9120-4402",
    "+62 813-7721-0094",
    "0821-6610-3385",
)
_SYNTHETIC_NPWPS: tuple[str, ...] = (
    "12.345.678.9-012.000",
    "45.678.901.2-405.000",
    "78.901.234.5-611.000",
)

# Hard negatives: zero PERSON / ADDRESS spans
_HARD_NEGATIVE_CORPUS: tuple[tuple[str, NerLanguage], ...] = (
    ("Mohon bantu cek status pengajuan kredit nasabah di cabang Jakarta Selatan hari ini.", "id"),
    ("Tim operasional PT Nusantara Teknologi sedang melakukan migrasi database PostgreSQL.", "id"),
    (
        "Silakan hubungi petugas customer service atau admin sistem jika terjadi kendala login.",
        "id",
    ),
    ("Laporan keuangan kuartal ketiga Bank Mandiri Syariah telah disetujui direksi.", "id"),
    (
        "Kebijakan privasi UU PDP No. 27 Tahun 2022 mewajibkan perlindungan "
        "data pribadi pelanggan.",
        "id",
    ),
    ("Karyawan baru wajib menghadiri sesi orientasi di kantor pusat minggu depan.", "id"),
    ("Kurir ekspedisi akan mengirimkan paket setelah pembayaran terverifikasi oleh kasir.", "id"),
    (
        "Pengguna dapat mengatur ulang kata sandi melalui menu pengaturan akun di aplikasi mobile.",
        "id",
    ),
    ("Direktur utama mengumumkan ekspansi layanan cloud ke wilayah Jawa Timur dan Bali.", "id"),
    ("Sistem mendeteksi lonjakan trafik HTTP 503 pada layanan gateway pembayaran.", "id"),
    ("Apakah fitur rehydration streaming SSE sudah aktif untuk semua tenant produksi?", "mixed"),
    (
        "Tolong review pull request untuk modul rate limiting Redis sebelum deployment Jumat.",
        "mixed",
    ),
    (
        "Setiap peserta pelatihan keamanan siber akan mendapatkan sertifikat digital dari panitia.",
        "id",
    ),
    ("Manajer produk meminta ringkasan metrik latency p95 dari benchmark minggu ini.", "mixed"),
    (
        "RS Harapan Bunda menyediakan layanan pendaftaran rawat jalan secara daring bagi pasien.",
        "id",
    ),
    ("Universitas Teknologi Nusantara membuka program magang bagi mahasiswa tingkat akhir.", "id"),
    ("Pemohon diharapkan melampirkan dokumen pendukung sesuai persyaratan administrasi.", "id"),
    (
        "Kementerian Komunikasi dan Digital menerbitkan panduan tata kelola kecerdasan artifisial.",
        "id",
    ),
    ("Bagaimana cara mengonfigurasi token budget bulanan per tenant di IronVeil?", "mixed"),
    ("Transaksi transfer antarbank sedang diproses melalui jaringan BI-FAST.", "id"),
    (
        "Pelanggan korporat dapat mengajukan penyesuaian limit transaksi melalui portal bisnis.",
        "id",
    ),
    (
        "Supervisor cabang akan memverifikasi laporan harian dari setiap teller "
        "sebelum pukul lima.",
        "id",
    ),
    (
        "CV Mitra Logistik Nusantara memperluas armada pengiriman untuk rute "
        "Sumatra dan Kalimantan.",
        "id",
    ),
    (
        "Pengembang backend diminta memastikan tidak ada API key yang tertulis di repositori Git.",
        "mixed",
    ),
    (
        "Please summarize the quarterly revenue report for our Jakarta and Singapore "
        "regional offices.",
        "en",
    ),
    (
        "The operations manager approved the incident postmortem for the payment gateway outage.",
        "en",
    ),
    (
        "All software engineers must rotate staging credentials after the infrastructure upgrade.",
        "en",
    ),
    ("Customers can submit refund requests through the self-service support portal anytime.", "en"),
    ("Our compliance team audited the privacy engine latency across CPU worker nodes.", "en"),
    (
        "Please check whether the ONNX Runtime session is ready before routing production traffic.",
        "en",
    ),
    ("The billing department reconciled invoice totals for enterprise tenants in Q4.", "en"),
    ("Could you explain the difference between masking personal data and redacting secrets?", "en"),
    ("Admin gudang mencatat stok barang masuk dari pemasok lokal di aplikasi inventaris.", "id"),
    ("Resepsionis gedung mengarahkan tamu undangan menuju ruang rapat lantai tiga.", "id"),
    (
        "Dokter jaga dan perawat sedang memeriksa jadwal shift malam di instalasi gawat darurat.",
        "id",
    ),
    ("Ketua panitia menyampaikan terima kasih kepada seluruh relawan dan sponsor acara.", "id"),
    (
        "Penjual wajib mencantumkan nomor resi pengiriman maksimal dua hari kerja setelah pesanan.",
        "id",
    ),
    ("Pembeli dapat mengajukan klaim garansi apabila produk diterima dalam kondisi rusak.", "id"),
    ("Koordinator lapangan memastikan seluruh perangkat jaringan berfungsi normal.", "id"),
    (
        "Anggota tim keamanan informasi melakukan pengujian penetrasi berkala pada endpoint API.",
        "id",
    ),
    (
        "Aplikasi mobile banking versi terbaru mendukung otentikasi biometrik "
        "dan notifikasi real-time.",
        "mixed",
    ),
    ("Staf HRD sedang menyiapkan jadwal wawancara untuk kandidat posisi data engineer.", "mixed"),
    (
        "Pimpinan proyek menyetujui arsitektur microservices berbasis container "
        "untuk layanan baru.",
        "mixed",
    ),
    (
        "Layanan pelanggan beroperasi 24 jam untuk membantu kendala kartu debit dan kartu kredit.",
        "id",
    ),
    (
        "Sekuriti kompleks perumahan menerapkan sistem akses kartu elektronik "
        "bagi seluruh penghuni.",
        "id",
    ),
    (
        "Petugas pajak mengingatkan wajib pajak badan untuk melaporkan SPT tahunan tepat waktu.",
        "id",
    ),
    (
        "Konsumen yang berbelanja di atas lima ratus ribu rupiah berhak atas bebas ongkos kirim.",
        "id",
    ),
    ("Operator pusat data memantau suhu ruang server dan kapasitas penyimpanan setiap jam.", "id"),
)


def _make_person(rng: random.Random, *, english: bool = False) -> str:
    if english:
        return rng.choice(_EN_NAMES)
    first = rng.choice(_ID_FIRST_NAMES)
    last = rng.choice(_ID_LAST_NAMES)
    if rng.random() < 0.15:
        middle = rng.choice(_ID_FIRST_NAMES)
        if middle != first:
            return f"{first} {middle} {last}"
    return f"{first} {last}"


def _make_address(rng: random.Random, *, english: bool = False) -> str:
    if english:
        return rng.choice(_EN_ADDRESSES)

    street = rng.choice(_STREET_NAMES)
    comp = rng.choice(_COMPLEX_NAMES)
    kel, kec, city, postal = rng.choice(_KELURAHAN_KECAMATAN)
    num = rng.randint(1, 240)
    rt = f"{rng.randint(1, 15):03d}"
    rw = f"{rng.randint(1, 12):03d}"
    blok = f"{rng.choice('ABCDEFGH')}{rng.randint(1, 25)}"
    floor = rng.randint(2, 28)
    unit = f"{floor:02d}{rng.choice('ABCD')}"
    tower = rng.choice("ABC")
    style = rng.randint(0, 11)

    if style == 0:
        return f"Jl. {street} No. {num}, {city} {postal}"
    if style == 1:
        return f"Jalan {street} No. {num}, RT {rt}/RW {rw}, {kel}, {kec}, {city} {postal}"
    if style == 2:
        return f"Komp. {comp} Blok {blok} No. {num}, {kec}, {city} {postal}"
    if style == 3:
        return f"Perum. {comp} Blok {blok}/{rng.randint(1, 18)}, {kel}, {city} {postal}"
    if style == 4:
        return f"Perum {comp} Blok {blok} No. {num}, {kec}, {city} {postal}"
    if style == 5:
        return f"Perumahan {comp} Blok {blok} No. {num}, {kel}, {city} {postal}"
    if style == 6:
        return f"Cluster {comp} Blok {blok} No. {num}, {kec}, {city} {postal}"
    if style == 7:
        return f"Gang {street} No. {num}A, RT {rt}/RW {rw}, {kel}, {city} {postal}"
    if style == 8:
        return f"Gg. {street} No. {num}, RT {rt}/RW {rw}, {city}"
    if style == 9:
        return (
            f"Apartemen {comp} Tower {tower} Lt. {floor} Unit {unit}, Jl. {street}, {city} {postal}"
        )
    if style == 10:
        return f"Apt. {comp} Tower {tower} Unit {unit}, {kec}, {city} {postal}"
    return f"Ruko {comp} Kav. {num}, Jl. {street}, {city}"


def _render_with_spans(
    parts: list[tuple[str, NerEntityType | None]],
) -> tuple[str, tuple[NerSpan, ...]]:
    text_chunks: list[str] = []
    spans: list[NerSpan] = []
    cursor = 0
    for chunk, entity_type in parts:
        start = cursor
        end = cursor + len(chunk)
        text_chunks.append(chunk)
        if entity_type is not None:
            spans.append(NerSpan(entity_type=entity_type, start=start, end=end, text=chunk))
        cursor = end
    return "".join(text_chunks), tuple(spans)


def generate_synthetic_ner_corpus(
    *,
    seed: int = 42,
    person_count: int = 550,
    address_count: int = 550,
    mixed_count: int = 750,
    hard_negative_count: int = 450,
) -> list[NerSample]:
    """Generate a deterministic, balanced synthetic NER corpus for PERSON & ADDRESS."""
    rng = random.Random(seed)
    samples: list[NerSample] = []
    seen_texts: set[str] = set()

    def _add(
        *,
        prefix: str,
        parts: list[tuple[str, NerEntityType | None]],
        language: NerLanguage,
        category: NerCategory,
    ) -> None:
        lowercase_prob = 0.23 if category in ("person", "address", "mixed") else 0.15
        if rng.random() < lowercase_prob:
            parts = [(chunk.lower(), entity_type) for chunk, entity_type in parts]
        text, raw_spans = _render_with_spans(parts)
        if text in seen_texts:
            return
        seen_texts.add(text)
        sample_id = f"syn_ner_{prefix}_{len(samples) + 1:05d}"
        validated = validate_ner_spans(text, raw_spans, sample_id=sample_id)
        samples.append(
            NerSample(
                sample_id=sample_id,
                text=text,
                spans=validated,
                language=language,
                category=category,
                source="ironveil_synthetic_ner_v2",
            )
        )

    # 1. PERSON-focused examples (ID, EN, code-switched)
    for idx in range(person_count * 2):
        if sum(1 for s in samples if s.category == "person") >= person_count:
            break
        is_en = idx % 5 == 0
        is_mixed = idx % 5 == 1
        p1 = _make_person(rng, english=is_en)
        p2 = _make_person(rng, english=is_en)
        hon = "" if is_en else rng.choice(_HONORIFICS)
        nik = rng.choice(_SYNTHETIC_NIKS)
        phone = rng.choice(_SYNTHETIC_PHONES)
        tpl = idx % 8

        if is_en:
            lang: NerLanguage = "en"
            if tpl % 2 == 0:
                parts: list[tuple[str, NerEntityType | None]] = [
                    ("Please escalate ticket #4812 assigned to ", None),
                    (p1, "PERSON"),
                    (" for approval by ", None),
                    (p2, "PERSON"),
                    (" before end of day.", None),
                ]
            else:
                parts = [
                    ("Account holder ", None),
                    (p1, "PERSON"),
                    (" requested a wire transfer confirmation via support chat.", None),
                ]
        elif is_mixed:
            lang = "mixed"
            parts = [
                ("Hi team, mohon follow up KYC request atas nama ", None),
                (hon, None),
                (p1, "PERSON"),
                (" yang kemarin di-review oleh ", None),
                (p2, "PERSON"),
                (".", None),
            ]
        else:
            lang = "id"
            if tpl == 0:
                parts = [
                    ("Nasabah atas nama ", None),
                    (hon, None),
                    (p1, "PERSON"),
                    (" mengajukan pembaruan data rekening tabungan.", None),
                ]
            elif tpl == 1:
                parts = [
                    ("Permohonan cuti dari ", None),
                    (hon, None),
                    (p1, "PERSON"),
                    (" telah disetujui oleh ", None),
                    (p2, "PERSON"),
                    (" selaku atasan langsung.", None),
                ]
            elif tpl == 2:
                parts = [
                    ("Konfirmasi pembayaran dari ", None),
                    (p1, "PERSON"),
                    (" (No. HP ", None),
                    (phone, None),
                    (") sudah masuk ke sistem kasir.", None),
                ]
            elif tpl == 3:
                parts = [
                    ("Verifikasi identitas pemohon ", None),
                    (p1, "PERSON"),
                    (" dengan NIK ", None),
                    (nik, None),
                    (" dinyatakan valid.", None),
                ]
            elif tpl == 4:
                parts = [
                    ("Tolong jadwalkan konsultasi medis antara ", None),
                    (hon, None),
                    (p1, "PERSON"),
                    (" dan pasien ", None),
                    (p2, "PERSON"),
                    (" besok pagi.", None),
                ]
            else:
                parts = [
                    ("Nama penerima manfaat pada polis asuransi ini adalah ", None),
                    (p1, "PERSON"),
                    (".", None),
                ]
        _add(prefix="per", parts=parts, language=lang, category="person")

    # 2. ADDRESS-focused examples (ID, EN, code-switched)
    for idx in range(address_count * 2):
        if sum(1 for s in samples if s.category == "address") >= address_count:
            break
        is_en = idx % 6 == 0
        addr = _make_address(rng, english=is_en)
        tpl = idx % 6
        if is_en:
            lang = "en"
            parts = [
                ("Ship the replacement hardware kit to ", None),
                (addr, "ADDRESS"),
                (" via express courier.", None),
            ]
        else:
            lang = "id" if idx % 6 != 1 else "mixed"
            if tpl == 0:
                parts = [
                    ("Alamat pengiriman kartu debit terbaru adalah ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            elif tpl == 1:
                parts = [
                    ("Please update the billing address to ", None),
                    (addr, "ADDRESS"),
                    (" untuk tagihan bulan depan.", None),
                ]
            elif tpl == 2:
                parts = [
                    ("Domisili sesuai KTP tercatat di ", None),
                    (addr, "ADDRESS"),
                    (" sejak tahun lalu.", None),
                ]
            elif tpl == 3:
                parts = [
                    ("Paket dokumen kontrak mohon dikirim ke ", None),
                    (addr, "ADDRESS"),
                    (" sebelum pukul 16.00 WIB.", None),
                ]
            elif tpl == 4:
                parts = [
                    ("Lokasi pemasangan perangkat internet berada di ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            else:
                parts = [
                    ("Alamat korespondensi: ", None),
                    (addr, "ADDRESS"),
                    (" (mohon konfirmasi ke kurir saat tiba).", None),
                ]
        _add(prefix="addr", parts=parts, language=lang, category="address")

    # 3. MIXED examples (PERSON + ADDRESS + optional Layer 1 IDs labeled O)
    for idx in range(mixed_count * 2):
        if sum(1 for s in samples if s.category == "mixed") >= mixed_count:
            break
        is_en = idx % 7 == 0
        is_mixed_lang = idx % 7 == 1
        p1 = _make_person(rng, english=is_en)
        addr = _make_address(rng, english=is_en)
        hon = "" if is_en else rng.choice(_HONORIFICS)
        nik = rng.choice(_SYNTHETIC_NIKS)
        npwp = rng.choice(_SYNTHETIC_NPWPS)
        phone = rng.choice(_SYNTHETIC_PHONES)
        tpl = idx % 6

        if is_en:
            lang = "en"
            parts = [
                ("Customer ", None),
                (p1, "PERSON"),
                (" resides at ", None),
                (addr, "ADDRESS"),
                (" and requested an updated invoice copy.", None),
            ]
        elif is_mixed_lang:
            lang = "mixed"
            parts = [
                ("Tolong update delivery order untuk ", None),
                (hon, None),
                (p1, "PERSON"),
                (" ke alamat ", None),
                (addr, "ADDRESS"),
                (" (contact: ", None),
                (phone, None),
                (").", None),
            ]
        else:
            lang = "id"
            if tpl == 0:
                parts = [
                    ("Data pemohon: ", None),
                    (hon, None),
                    (p1, "PERSON"),
                    (", NIK ", None),
                    (nik, None),
                    (", berdomisili di ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            elif tpl == 1:
                parts = [
                    ("Kirimkan surat penagihan atas nama ", None),
                    (p1, "PERSON"),
                    (" (NPWP ", None),
                    (npwp, None),
                    (") ke ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            elif tpl == 2:
                parts = [
                    ("Penerima paket: ", None),
                    (p1, "PERSON"),
                    (" | Alamat: ", None),
                    (addr, "ADDRESS"),
                    (" | HP: ", None),
                    (phone, None),
                ]
            elif tpl == 3:
                parts = [
                    ("Pelanggan ", None),
                    (hon, None),
                    (p1, "PERSON"),
                    (" melaporkan gangguan layanan di ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            elif tpl == 4:
                p2 = _make_person(rng)
                parts = [
                    ("Pengirim ", None),
                    (p1, "PERSON"),
                    (" menitipkan dokumen untuk ", None),
                    (p2, "PERSON"),
                    (" di ", None),
                    (addr, "ADDRESS"),
                    (".", None),
                ]
            else:
                parts = [
                    ("Nama: ", None),
                    (p1, "PERSON"),
                    ("\nAlamat Domisili: ", None),
                    (addr, "ADDRESS"),
                    ("\nStatus: Aktif", None),
                ]
        _add(prefix="mix", parts=parts, language=lang, category="mixed")

    # 4. HARD NEGATIVE examples (zero PERSON / ADDRESS)
    for base_text, lang in _HARD_NEGATIVE_CORPUS:
        _add(prefix="hn", parts=[(base_text, None)], language=lang, category="hard_negative")

    # Parametric hard-negative variations (roles, companies, standalone cities, tickets)
    roles = (
        "nasabah",
        "pelanggan",
        "karyawan",
        "petugas",
        "admin",
        "kurir",
        "direktur",
        "manajer",
        "teller",
        "operator",
        "dokter",
        "resepsionis",
        "supervisor",
        "pemohon",
    )
    orgs = (
        "PT Cakrawala Digital",
        "PT Sinar Mandiri Jaya",
        "CV Karya Bersama",
        "Bank Sentosa Indonesia",
        "RS Mitra Medika",
        "Universitas Karya Bangsa",
        "Koperasi Sejahtera",
        "PT Global Logistik",
    )
    cities = (
        "Jakarta",
        "Bandung",
        "Surabaya",
        "Semarang",
        "Yogyakarta",
        "Medan",
        "Makassar",
        "Denpasar",
        "Singapura",
        "Balikpapan",
    )
    topics = (
        "rekonsiliasi transaksi bulanan",
        "pemeliharaan server produksi",
        "audit kepatuhan UU PDP",
        "pelatihan keamanan informasi",
        "verifikasi dokumen korporat",
        "evaluasi performa SLA layanan",
        "sinkronisasi data inventaris",
        "pembaruan kebijakan anggaran token",
    )

    hn_count = sum(1 for s in samples if s.category == "hard_negative")
    attempts = 0
    while hn_count < hard_negative_count and attempts < hard_negative_count * 5:
        attempts += 1
        role = rng.choice(roles)
        org = rng.choice(orgs)
        city = rng.choice(cities)
        topic = rng.choice(topics)
        ticket = rng.randint(1000, 9999)
        eponym_name = _make_person(rng)
        variant = attempts % 9
        if variant == 0:
            text = (
                f"Tim {role} di {org} cabang {city} sedang menyelesaikan {topic} "
                f"untuk tiket #{ticket}."
            )
            lang = "id"
        elif variant == 1:
            text = (
                f"Mohon konfirmasi jadwal {topic} dari {org} wilayah {city} sebelum rapat dimulai."
            )
            lang = "id"
        elif variant == 2:
            text = (
                f"Setiap {role} wajib mengikuti prosedur {topic} sesuai standar operasional {org}."
            )
            lang = "id"
        elif variant == 3:
            text = (
                f"Please review ticket #{ticket} regarding {topic} for our {city} branch at {org}."
            )
            lang = "mixed"
        elif variant == 4:
            text = (
                f"Laporan harian {role} cabang {city} menunjukkan status sistem "
                "normal tanpa insiden."
            )
            lang = "id"
        elif variant == 5:
            text = (
                f"Instalasi gawat darurat RSUP Dr. {eponym_name} di {city} "
                f"membuka layanan rujukan 24 jam."
            )
            lang = "id"
        elif variant == 6:
            text = (
                f"Tim farmasi RSUD Dr. {eponym_name} melaporkan ketersediaan stok obat "
                f"untuk wilayah {city}."
            )
            lang = "id"
        elif variant == 7:
            text = (
                f"Jadwal penerbangan kargo dari Bandara Internasional {eponym_name} "
                f"menuju {city} berjalan tepat waktu."
            )
            lang = "id"
        else:
            landmark_prefix = rng.choice(
                ("Universitas", "Stadion Utama", "Taman Budaya", "Pelabuhan")
            )
            text = (
                f"Kegiatan seminar nasional di {landmark_prefix} {eponym_name} {city} "
                f"membahas {topic}."
            )
            lang = "id"
        before = len(samples)
        _add(prefix="hn", parts=[(text, None)], language=lang, category="hard_negative")
        if len(samples) > before:
            hn_count += 1

    return samples
