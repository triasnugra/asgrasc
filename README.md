# Mesin Scalping Eliz (v2)

Mesin **analisis** scalping crypto berbasis aturan, diturunkan dari metode @eliz883 (video YouTube + postingan X).
Output: sinyal LONG/SHORT dengan entry (limit), SL, TP1/TP2, skor transparan, dan dashboard GitHub Pages.
**Tidak ada auto-trading.** Bukan saran finansial, bukan jaminan profit; semua angka adalah hipotesis operasional.

## Setup 5 menit
1. Buat repo kosong di GitHub, upload **isi** zip ini ke root (`index.html`, `config.yaml`, `scalp/`, `.github/` harus langsung di root).
   Folder `.github` tersembunyi dan sering terlewat saat drag-and-drop; kalau perlu pakai `git add -A && git push`.
2. **Settings → Actions → General → Workflow permissions → Read and write permissions.**
3. **Settings → Pages → Source: GitHub Actions.**
4. **Actions → run-analysis → Run workflow** (centang `demo` untuk uji data sintetis tanpa menulis ledger).
5. Dashboard: `https://<user>.github.io/<repo>/` (muncul setelah job `deploy` hijau).
6. (Disarankan) **Actions → run-backtest → Run workflow** untuk mengisi halaman Performa. Berjalan juga otomatis harian.

Cron tiap 15 menit. State disimpan di `data/signals.jsonl` (append-only) dan `data/outcomes.json`; commit memakai `[skip ci]`
dan hanya terjadi jika ledger berubah. Test gagal = job `deploy` tidak jalan.

Lokal: `pip install -r requirements.txt && python -m pytest tests -q && python -m scalp.main --demo && python -m scalp.report.build --data-dir data/_demo && python -m http.server -d site 8000`

## 1. Post-mortem mesin lama (dihitung ulang dari `trades.csv`, 45 hari, 282 trade tertutup)
Win rate 37,9%, rata-rata +0,16R, total +45,3R, profit factor 1,23 (cocok dengan `summary.json`). Angka "49%" **tidak ditemukan** di file mana pun.

| # | Hipotesis kegagalan | Bukti dari file |
|---|---|---|
| 1 | **SL terlalu rapat; fee memakan edge.** Lantai SL 0,7% | Median SL 0,70%; 200 dari 282 trade ber-SL 0,5-0,8%. Fee rata-rata 0,125R/trade; setiap loss = -1,14R. Median R = -1,10. 28% loss selesai <= 1 jam, 59% <= 3 jam. Sumber (video) menyebut SL scalp 1-1,5% membuat hasil "separuh baik, separuh buruk" dan SL leverage 2-4% |
| 2 | **Satu regime / satu arah.** Hasil adalah beta pasar turun, bukan edge | 257 SHORT (91%): win 39,7%, +0,22R. 25 LONG: win 20%, -0,46R (n kecil). R mingguan berayun -29 s/d +44 |
| 3 | **Edge menumpuk di ekor & beberapa koin; sinyal berkorelasi** | 10 trade terbaik = +52,2R (lebih besar dari total +45,3R); rata-rata R tanpa 5 terbaik = +0,05. DOGE+ETH = +72,8R, BTC = -22,9R. CI95 per-hari: -1,46 s/d +3,72R (mencakup nol) |
| 4 | **Limit pending basi/jauh dari harga.** | 253 dari 406 sinyal PENDING LIMIT; 48% dibatalkan. 119 dari 122 pembatalan = "TP1 tercapai sebelum entry terisi". Jarak entry-harga di `signal_log`: median 1,01% (n=20) |
| 5 | **Sesi likuiditas tipis lemah** (eksploratif!) | Entri jam 00-07 UTC: n=82, win 24%, -0,33R vs sesi lain +0,33R. Dari ~24 irisan data, bisa kebetulan; tidak dipakai untuk menyetel parameter |

Sampel kecil: LONG n=25, forward test n=7 (win 57%, status file sendiri: UNVERIFIABLE). Tidak ada kesimpulan statistik yang sah dari keduanya.

### Beda dari mesin lama
| Hipotesis | Desain baru |
|---|---|
| 1 SL rapat + fee | SL struktural + buffer 0,3 ATR; minimum 1,0% (diperlebar) dan **maksimum 4% (dibuang, tidak dilebarkan)**; veto bila fee > 0,18R; fee dalam R pada semua evaluasi; RR gabungan >= 1,5 ke target struktural |
| 2 Satu regime | Bias H4 + BTC sebagai filter; melawan bias butuh RR >= 2 dan >= 2 konfirmasi; laporan per-arah, per-fold waktu, dan IS/OOS; sinyal ditandai UNVERIFIABLE sampai >= 150 trade & >= 20 minggu |
| 3 Ekor & korelasi | Maks 1 sinyal aktif per koin, maks 5 aktif, 10/hari, dedup zona, cooldown setelah SL; CI95 dihitung **per hari** (bukan per trade); statistik per koin/trigger/sesi/jam terlihat di dashboard |
| 4 Limit basi | Sinyal dibuang jika harga > 1 ATR H1 dari entry, retest sudah terjadi ("consumed"), TP1/SL sudah tersentuh setelah pemicu; masa berlaku 6 jam; CANCELED/EXPIRED/INVALID dihitung terpisah, bukan hasil trade |
| 5 Sesi tipis | Gerbang volume adaptif (rata-rata 4 candle H1 < 0,6x median 72 = blok) dan akhir pekan menaikkan ambang skor; kalender no-trade di `config.yaml`; tidak ada filter jam yang disetel dari data lama |

Perbaikan evaluasi: candle **1 menit** (bukan 15m); SL/TP di candle yang sama dihitung SL dan ditandai `ambiguous`; ledger append-only dengan hash parameter per sinyal (perubahan terdeteksi, `Integritas ledger` di dashboard).

## 2. Aturan sumber -> modul
| Aturan (video/postingan) | Modul |
|---|---|
| Tengah range = no-man's land, tidak ada sinyal juga valid | `core/scoring.py` (veto), `core/structure.py` (`Range.position`) |
| Range, key level, Monday high/low, swing, FVG, level bulat, zona makin aus (pantulan ke-1 > ke-2 > ke-3) | `core/structure.py` |
| Trigger 1: stop-run/deviation + retest, three-tap | `core/triggers.py::find_stop_run` |
| Trigger 2: breakout **close + volume**, entry di retest | `find_break_retest` |
| Trigger 3: reclaim; momentum -> pullback ke zona (Fib 0.5-0.75) -> konfirmasi | `find_reclaim`, `find_pullback` |
| BTC sebagai filter altcoin, EMA flip, struktur HH/HL | `core/bias.py` |
| Likuiditas "menunjukkan ke mana, bukan kapan" (proksi: equal highs/lows belum tersapu, spike volume) | `structure.liquidity_pools`, bobot kecil di skor |
| Invalidasi dekat, SL leverage 2-4%, RR, TP bertingkat, BE setelah TP1 | `core/risk.py` |
| Kualitas > kuantitas, tidak mengejar harga | `core/gate.py`, jarak entry maks 1 ATR |
| Forward test ketat, bukan hanya backtest | `tracker/`, `backtest/run.py` |

## 3. Struktur
`config.yaml` (semua parameter) · `scalp/data` (provider Binance→Bitget→OKX→Bybit→Gate, indikator, universe, fixture sintetis) · `scalp/core` (structure, triggers, bias, scoring, risk, gate, pipeline) · `scalp/tracker` (ledger, evaluator 1m) · `scalp/backtest/run.py` · `scalp/report` · `index.html` · `tests/` (24 tes) · `.github/workflows/`.

## 4. Backtest & anti-overfitting
`python -m scalp.backtest.run --days 30 --sensitivity`: kode yang sama dengan live, tanpa lookahead, fee+slippage, evaluasi 1m, walk-forward (3 fold + 60/40 IS/OOS), sensitivitas 4 parameter. Parameter **tidak** disetel pada data lama maupun hasil backtest; ubah hanya dengan bukti statistik dari forward test, catat `config_hash`.

## 5. Asumsi & batasan jujur
- **Parser provider belum diuji koneksi live** (lingkungan pengembangan tidak bisa menjangkau exchange); hanya diuji dengan payload contoh. Run pertama: cek halaman *Status mesin*. Runner GitHub (AS) sering diblokir Binance (HTTP 451); fallback otomatis ke provider lain.
- Universe memakai pasar **spot** USDT. Harga futures/funding/likuidasi nyata tidak dimodelkan.
- Heatmap Coinglass/Hyblock tidak punya API gratis: hanya proksi. Kedalaman order book, OI, funding **tidak** diimplementasikan.
- Filter token leveraged memakai akhiran nama; koin sah yang berakhiran UP/DOWN bisa ikut tersaring (pakai `whitelist`).
- Indikator ditulis sendiri (pandas/numpy), tanpa `pandas-ta-classic`, agar tidak ada risiko gagal install.
- Semua ambang (ATR, volume, tol, bobot skor) adalah hipotesis; jadwal cron GitHub bisa tertunda, cek harga terkini sebelum bertindak.
- Data uji di `tests/` sintetis, bukan data pasar; lolosnya tes hanya membuktikan logika berjalan sesuai desain, bukan adanya edge.
