# IronVeil — Catatan Tanya-Jawab (FAQ & Study Notes)

Dokumen hidup berisi pertanyaan konseptual & jawaban teknis yang sudah kita bahas. Setiap kali ada konsep baru atau hal yang lupa, rujuk ke sini (atau tambahkan entri baru).

---

### Q1: Bukankah use case IronVeil sedikit karena cuma integrasi OpenAI API (`POST /v1/chat/completions`)?
**Jawab:**
Tidak—`POST /v1/chat/completions` itu **bukan use case-nya, melainkan *colokan standar*-nya**. Hampir semua aplikasi AI modern (chatbot CS bank, HR assistant, coding copilot, RAG dokumen, LangChain, Vercel AI SDK) berbicara lewat protokol OpenAI.

Artinya, **1 proxy = langsung bisa dipasang di depan semua use case perusahaan Indonesia** yang takut melanggar UU PDP No. 27/2022. Nilai asli IronVeil bukan di *forwarding HTTP*, melainkan di mesin di tengahnya: PII masking/rehydration saat streaming, secret redaction, prompt injection defense, fail-closed gate, cost routing, dan non-PII audit log.

---

### Q2: Bagaimana cara user/aplikasi connect ke IronVeil, dan bagaimana dengan API key LLM mereka masing-masing?
**Jawab:**
Di dunia nyata (pola enterprise seperti LiteLLM/Portkey), ada 2 mode:

1. **Mode Default IronVeil (Self-Hosted di VPC Perusahaan + Virtual Key):**
   - Perusahaan men-deploy IronVeil di server/VPC mereka sendiri.
   - Tim Infra menaruh **1 API key LLM asli** (mis. Gemini/OpenAI) di `.env` / Secret Manager server IronVeil.
   - Setiap aplikasi internal (App CS, App HR, App Finance) hanya diberi **Virtual Key (`Authorization: Bearer iv_...`)** yang hash-nya disimpan di tabel `tenants` Postgres.
   - *Keuntungan:* Aplikasi internal tidak pernah pegang API key Gemini asli. Jika 1 aplikasi bocor, cukup cabut 1 Virtual Key tanpa rotasi kunci seluruh perusahaan.
2. **Mode Opsional Masa Depan — BYOK (Bring Your Own Key):**
   - Jika suatu saat dipakai multi-org SaaS di mana tiap tenant punya akun LLM sendiri, client bisa mengirim header `X-Upstream-Api-Key` per request yang langsung diteruskan lewat HTTPS tanpa pernah disimpan di database.

---

### Q3: Kenapa perlu Redis dengan TTL 60–120 detik? Kenapa tidak pakai variabel `dict` di RAM Python saja?
**Jawab:**
Secara jujur, di 1 proses Python tunggal, `dict` lokal di RAM memang bisa dipakai untuk 1 request. Kita tetap memakai **Redis (mode RAM-only) + TTL** karena 3 alasan produksi:
1. **Safety net anti memory-leak:** Normalnya IronVeil langsung memanggil `DEL iv:vault:{request_id}` di blok `finally` begitu respons/stream selesai (umur data cuma ~1–4 detik). Jika client memutus koneksi di tengah streaming SSE atau worker Python crash, **TTL menjamin PII otomatis terhapus** dan tidak menumpuk di RAM.
2. **Multi-worker / Production-ready:** Saat jalan dengan banyak worker (`uvicorn --workers 4` atau Kubernetes), state di RAM lokal tidak bisa dibaca antar-worker.
3. **Wajib untuk Milestone 3:** Token-Budget Rate Limiter butuh counter atomik (`INCRBY`) lintas worker di Redis.

> **Catatan keamanan:** Di `docker-compose.yml`, Redis dikonfigurasi **RAM-only** (`save ""` dan `appendonly no`) agar 0 byte PII pernah menyentuh hard disk.

---

### Q4: Deteksi NIK, NPWP, HP, Kartu, dan Secret di V1 (Milestone 1) pakai apa dan bagaimana alurnya?
**Jawab:**
Di **Milestone 1 (Layer 1 — Deterministic + Context-Aware)**, kita belum pakai model AI berat, tapi juga bukan regex polos:

1. **Text Normalization:** Menangkap angka yang dipisah spasi/strip (`3174-0112-0595-0001` atau `3174 0112 0595 0001`) sambil tetap menyimpan posisi karakter aslinya di teks.
2. **Structural Validators + Presidio Context Scoring:**
   - **NIK (16 digit):** Cek kode provinsi valid (`11`–`94`), tanggal lahir (`01`–`31` pria, `41`–`71` wanita karena aturan `+40`), bulan (`01`–`12`). Ditambah **Presidio Context Boost**: kata `"NIK"`, `"KTP"`, `"identitas"` di sekitar angka menaikkan skor; kata `"order"`, `"resi"`, `"VA"`, `"invoice"` menurunkan skor agar tidak *false positive*.
   - **NPWP:** Pola 15 digit (`XX.XXX.XXX.X-XXX.XXX`) atau 16 digit dengan konteks pajak.
   - **No HP Indonesia:** `+628...` / `08...` (10–13 digit).
   - **Kartu Kredit / Rekening:** Cek panjang digit + validasi checksum matematika **Luhn**.
3. **Secret & Credential Scanner:**
   - **Known-Prefix Pattern:** `sk-...` (OpenAI), `AIza...` (Google/Gemini), `AKIA...` (AWS), `ghp_...` (GitHub), JWT (`eyJ...`), DB URI (`postgres://...`).
   - **Shannon Entropy:** Mengukur tingkat keacakan string di dekat kata kunci `key`, `secret`, `token`, `password` untuk menangkap API key custom.

*(Untuk **unstructured PII** seperti nama orang & alamat bebas—"Budi Santoso di Jl. Sudirman"—akan dipasang di **Milestone 2** menggunakan model AI `GLiNER ONNX` secara paralel.)*

---

### Q5: Apa bedanya Masking vs Redaction?
**Jawab:**
- **Masking (untuk Personal Data):** Penggantian **dua arah (reversible)**. Contoh: `3174011205950001` → `<IV_NIK_1>`, dikirim ke LLM, lalu dikembalikan lagi (**Rehydration**) menjadi `3174011205950001` di jawaban ke user agar aplikasi CS/HR tetap berguna.
- **Redaction (untuk Secret):** Penggantian **satu arah (irreversible)**. Contoh: `sk-proj-xxxx` → `<REDACTED_SECRET_1>`. Tidak pernah disimpan di Redis dan tidak pernah dikembalikan di jawaban (atau langsung ditolak `HTTP 400` jika tenant menyalakan mode `strict_block_secrets`).

---

### Q6: Apa itu Per-Request Ephemeral Vault dan bagaimana cara kerjanya di percakapan multi-turn?
**Jawab:**
**Ephemeral Vault** adalah tempat penyimpanan sementara peta `<IV_NIK_1> → 3174011205950001` yang **hanya hidup selama 1 Request**.
- Di Turn 1: IronVeil scan prompt → simpan mapping di Redis → rehydrate jawaban → langsung hapus (`DEL`).
- Di Turn 2 (mis. 5 menit kemudian): OpenAI SDK otomatis mengirim ulang seluruh riwayat `messages[]` (yang sudah berisi teks asli). IronVeil men-scan ulang seluruh `messages[]` (termasuk role `system`, `user`, `assistant`) dan membuat mapping baru khusus untuk Request Turn 2.
- *Keuntungan:* Client tidak perlu mengirim header session khusus (*true drop-in*), dan PII tidak pernah mengendap lama di Redis (patuh asas minimisasi data UU PDP).

---

### Q7: Apa itu Fail-Closed (`HTTP 503`)?
**Jawab:**
Jika salah satu detector privasi crash/timeout atau Redis tidak bisa dijangkau, IronVeil **wajib menolak request (`HTTP 503 privacy_engine_unavailable`)** dan **dilarang** meloloskan teks mentah ke LLM upstream.

Alasannya: di bawah UU PDP, 1 kali data nasabah bocor ke cloud AI luar negeri jauh lebih fatal daripada request gagal sementara yang bisa di-retry oleh aplikasi client.

---

### Q8: Sekarang kita yang jadi proxy—bagaimana menjamin IronVeil sendiri lebih aman dan tidak membocorkan/menyimpan data user?
**Jawab:**
Ada 4 pilar jaminan keamanan (Threat Model) IronVeil:
1. **Self-Hosted di VPC Perusahaan Sendiri:** Perusahaan men-deploy Docker IronVeil di infrastruktur internal mereka. Data mentah tidak pernah keluar dari pagar jaringan perusahaan; yang keluar ke cloud AI luar negeri hanyalah placeholder kosong (`<IV_NIK_1>`).
2. **Zero Disk Persistence untuk PII:** Redis jalan di mode RAM-only (`save ""`, `appendonly no`), langsung di-`DEL` selesai request, tidak pernah ditulis ke PostgreSQL, dan tidak pernah di-print ke application log.
3. **Skema Audit Struktural Non-PII:** Tabel `audit_logs` di PostgreSQL secara skema tidak punya kolom untuk menyimpan teks prompt/jawaban—hanya angka agregat (`{"NIK": 1}`), plus trigger anti-`UPDATE`/`DELETE`.
4. **Fail-Closed, Hashed Keys, & Auditable:** Error privasi selalu menghasilkan `503`, Virtual Key di-hash SHA-256, dan seluruh kode open-source sehingga bisa diaudit langsung plus dibuktikan lewat automated test (0 raw PII di DB & log).

---

### Q9: Bukankah pakai Virtual Key (`iv_...`) + setting env terpisah itu ribet untuk setup dan hosting?
**Jawab:**
Untuk proyek kecil 1 developer memang terasa ada 1 langkah tambahan di awal, tetapi di perusahaan dengan beberapa aplikasi internal justru **sebaliknya**: tanpa **Virtual Key** jauh lebih ribet dan berisiko.

Perbandingan di perusahaan dengan 5 aplikasi (CS, HR, Finance, Copilot, Docs):
- **Tanpa IronVeil / Virtual Key:** Kelima repo tetap harus punya `.env` masing-masing, tetapi semuanya memegang API key **Upstream Provider** asli yang sama. Jika 1 key bocor atau ada karyawan resign, tim harus merotasi key di *semua 5 server sekaligus*. Tagihan token pun tercampur jadi 1 tanpa tahu tim mana yang boros.
- **Dengan IronVeil + Virtual Key:** Jumlah baris `.env` di tiap aplikasi tetap sama (`OPENAI_BASE_URL` + `OPENAI_API_KEY=iv_...`), tetapi API key Gemini/OpenAI asli hanya ditaruh di **1 tempat** (IronVeil). Jika 1 aplikasi bocor, cukup nonaktifkan 1 **Virtual Key** di tabel `tenants` tanpa mengganggu aplikasi lain, dan **Audit Record** serta *token budget* otomatis terpisah per **Tenant**.

*(Analogi backend: mirip **Kong / AWS API Gateway**—ada 1 pintu masuk di awal, tetapi begitu jalan, manajemen akses, audit, dan rate limit seluruh service jauh lebih mudah. Saat development lokal nanti, kita sediakan skrip CLI 1 baris untuk generate Virtual Key dalam 1 detik.)*

---

### Q10: Karena di-deploy Self-Hosted di VPC perusahaan, berarti IronVeil ini semacam produk open-source?
**Jawab:**
**Ya, tepat.** IronVeil dirancang sebagai **open-source self-hosted AI gateway**—persis seperti **LiteLLM Proxy**, **Kong Gateway**, **Supabase**, atau **Sentry**.

Di industri nyata, software keamanan & infrastruktur data biasanya memakai model **Open-Core / Self-Hosted**:
- **Core Open-Source:** Kode terbuka dan bisa dijalankan langsung lewat Docker/Kubernetes di dalam VPC perusahaan sendiri.
- **Kenapa perusahaan regulasi ketat (bank, fintech, healthtech) suka model ini?** Karena tim security mereka bisa mengaudit langsung kode sumbernya untuk memastikan tidak ada pengiriman data diam-diam ke pihak ketiga, sekaligus memastikan **Personal Data** tidak pernah keluar dari jaringan internal mereka.

---

### Q11: Bagaimana cara membaca diagram alur (flowchart) Request Lifecycle di `docs/ARCHITECTURE.md` dari awal sampai akhir?
**Jawab:**
Bayangkan ada 1 pesan nyata masuk dari **App CS Bank**: `"Cek klaim NIK 3174011205950001"`. Ini perjalanan pesan itu melewati tiap kotak di diagram:

1. **`Client` → `Auth` (`POST /v1/chat/completions`):**
   Aplikasi mengirim request format OpenAI dengan header `Authorization: Bearer iv_cs_bank_123`. Kotak `Auth` (mirip Auth Guard di NestJS / Security Filter di Spring Boot) mengecek **Virtual Key** di PostgreSQL.
   - *Panah `401 Invalid`:* Jika kunci salah/nonaktif, langsung ditolak (`HTTP 401`) dan selesai.
2. **`Auth` → `Privacy Engine (Layer 1 + Layer 2)`:**
   Pesan diperiksa untuk mencari **Personal Data** (Layer 1 validator NIK/NPWP/HP/Secret + Layer 2 AI NER di M2). Ada 3 cabang keluar:
   - *Panah `503 Fail-Closed`:* Jika detector crash/timeout, request langsung ditolak (`HTTP 503`) agar data mentah tidak pernah bocor.
   - *Panah `400`:* Jika ada **Secret** (mode strict) atau *prompt injection* (M3), langsung ditolak (`HTTP 400`).
   - *Jalur Normal:* `3174011205950001` diganti menjadi **Placeholder** `<IV_NIK_1>`.
3. **`Privacy Engine` → `Ephemeral Vault (Redis)` & `Upstream Adapter`:**
   - *Ke Redis (`Store Mapping TTL`):* Menitipkan catatan sementara `<IV_NIK_1> = 3174011205950001` (TTL 120s).
   - *Ke Upstream (`Masked Payload`):* Mengirim teks yang sudah aman (`"Cek klaim NIK <IV_NIK_1>"`) ke Gemini/OpenAI lewat HTTP.
4. **`Upstream` → `Stream Rehydrator (Sliding Window)`:**
   Gemini membalas (baik 1 JSON utuh = *Non-stream*, atau kata demi kata seperti ChatGPT = *SSE Stream*): `"Klaim <IV_NIK_1> disetujui."`
   - *Kenapa `Sliding Window`?* Saat streaming, `<IV_NIK_1>` bisa terbelah di 2 paket jaringan (`"<IV_N"` + `"IK_1>"`). *Sliding Window* menahan sementara potongan teks yang diawali `<IV_` sampai paket berikutnya datang agar bisa disambung dan diganti utuh.
5. **`Vault` → `Rehydrator` → `Client` (`Fetch & Delete Mapping`):**
   `Rehydrator` mengambil nilai asli dari Redis, mengubah `<IV_NIK_1>` kembali menjadi `3174011205950001` untuk dikirim ke **Client**, lalu **langsung menghapus** catatan itu dari Redis.
6. **`Rehydrator` -.-> `Audit Logger (PostgreSQL)` (`Non-PII Event`):**
   Panah putus-putus berarti pencatatan di belakang layar: IronVeil menyimpan 1 baris **Audit Record** (`{"NIK": 1}`, latency, status) ke PostgreSQL tanpa pernah menyimpan teks chat atau angka NIK aslinya.
