import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
import time

st.set_page_config(page_title="Smart ICU Ward 2.0 - 4-Bed AI Control Room", layout="wide")
st.title("🏥 SMART ICU WARD 2.0: Sistem Triase, Prediksi & Zonasi Bangsal Cerdas (4 Pasien Aktif)")
st.markdown(
    "**Integrasi 4 Pilar AI:** `NEWS2 (Expert System)` + `KNN (Supervised ML)` + `K-Means Clustering (Unsupervised ML)` + `Propositional & First-Order Logic (FOL)`"
)

# ==============================================================================
# 1. TRAINING MODEL SUPERVISED LEARNING (KNN - PREDIKSI PERBURUKAN DINI)
# ==============================================================================
@st.cache_resource
def latih_model_knn():
    np.random.seed(42)
    n_samples = 200
    suhu = np.random.uniform(35.0, 41.0, n_samples)
    hr = np.random.randint(45, 145, n_samples)
    spo2 = np.random.randint(85, 100, n_samples)
    sbp = np.random.randint(85, 200, n_samples)
    rr = np.random.randint(10, 30, n_samples)

    X = np.column_stack([suhu, hr, spo2, sbp, rr])
    y = ((hr > 105) & (spo2 < 94) | (suhu > 38.5) & (rr > 22) | (sbp < 98)).astype(int)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X, y)
    return model, X, y

knn_model, X_train_knn, y_train_knn = latih_model_knn()

# ==============================================================================
# 2. RULE ENGINE NEWS2 (EXPERT SYSTEM PENILAIAN KLINIS)
# ==============================================================================
def hitung_news2(suhu, hr, spo2, sbp, rr, o2_tambahan, avpu_terganggu):
    skor = 0
    skor_merah = False
    rincian = []

    # 1. Laju Napas (RR)
    if rr <= 8:
        s_rr, rule_rr = 3, "≤ 8 /mnt (Skor 3 - Merah)"
        skor_merah = True
    elif rr >= 25:
        s_rr, rule_rr = 3, "≥ 25 /mnt (Skor 3 - Merah)"
        skor_merah = True
    elif 21 <= rr <= 24:
        s_rr, rule_rr = 2, "21–24 /mnt (Skor 2)"
    elif 9 <= rr <= 11:
        s_rr, rule_rr = 1, "9–11 /mnt (Skor 1)"
    else:
        s_rr, rule_rr = 0, "12–20 /mnt (Normal)"
    skor += s_rr
    rincian.append({"Parameter": "Laju Napas (RR)", "Nilai": f"{rr} /mnt", "Acuan Terpenuhi": rule_rr, "Sub-Skor": s_rr})

    # 2. Saturasi Oksigen (SpO2)
    if spo2 <= 91:
        s_spo2, rule_spo2 = 3, "≤ 91% (Skor 3 - Merah)"
        skor_merah = True
    elif 92 <= spo2 <= 93:
        s_spo2, rule_spo2 = 2, "92–93% (Skor 2)"
    elif 94 <= spo2 <= 95:
        s_spo2, rule_spo2 = 1, "94–95% (Skor 1)"
    else:
        s_spo2, rule_spo2 = 0, "≥ 96% (Normal)"
    skor += s_spo2
    rincian.append({"Parameter": "Saturasi O2 (SpO2)", "Nilai": f"{spo2}%", "Acuan Terpenuhi": rule_spo2, "Sub-Skor": s_spo2})

    # 3. Oksigen Tambahan
    if o2_tambahan:
        s_o2, rule_o2 = 2, "Ya / Terpasang O2 (Skor 2)"
    else:
        s_o2, rule_o2 = 0, "Tidak / Udara Ruangan (Normal)"
    skor += s_o2
    rincian.append({"Parameter": "Oksigen Tambahan", "Nilai": "Ya" if o2_tambahan else "Tidak", "Acuan Terpenuhi": rule_o2, "Sub-Skor": s_o2})

    # 4. Tekanan Darah Sistolik (SBP)
    if sbp <= 90:
        s_sbp, rule_sbp = 3, "≤ 90 mmHg (Skor 3 - Merah)"
        skor_merah = True
    elif sbp >= 220:
        s_sbp, rule_sbp = 3, "≥ 220 mmHg (Skor 3 - Merah)"
        skor_merah = True
    elif 91 <= sbp <= 100:
        s_sbp, rule_sbp = 2, "91–100 mmHg (Skor 2)"
    elif 101 <= sbp <= 110:
        s_sbp, rule_sbp = 1, "101–110 mmHg (Skor 1)"
    else:
        s_sbp, rule_sbp = 0, "111–219 mmHg (Normal)"
    skor += s_sbp
    rincian.append({"Parameter": "Tekanan Darah (SBP)", "Nilai": f"{sbp} mmHg", "Acuan Terpenuhi": rule_sbp, "Sub-Skor": s_sbp})

    # 5. Denyut Jantung (HR)
    if hr <= 40:
        s_hr, rule_hr = 3, "≤ 40 bpm (Skor 3 - Merah)"
        skor_merah = True
    elif hr >= 131:
        s_hr, rule_hr = 3, "≥ 131 bpm (Skor 3 - Merah)"
        skor_merah = True
    elif 111 <= hr <= 130:
        s_hr, rule_hr = 2, "111–130 bpm (Skor 2)"
    elif (41 <= hr <= 50) or (91 <= hr <= 110):
        s_hr, rule_hr = 1, "41–50 atau 91–110 bpm (Skor 1)"
    else:
        s_hr, rule_hr = 0, "51–90 bpm (Normal)"
    skor += s_hr
    rincian.append({"Parameter": "Denyut Jantung (HR)", "Nilai": f"{hr} bpm", "Acuan Terpenuhi": rule_hr, "Sub-Skor": s_hr})

    # 6. Tingkat Kesadaran (AVPU)
    if avpu_terganggu:
        s_avpu, rule_avpu = 3, "V/P/U Terganggu (Skor 3 - Merah)"
        skor_merah = True
    else:
        s_avpu, rule_avpu = 0, "Alert / Sadar Penuh (Normal)"
    skor += s_avpu
    rincian.append({"Parameter": "Kesadaran (AVPU)", "Nilai": "Terganggu" if avpu_terganggu else "Alert", "Acuan Terpenuhi": rule_avpu, "Sub-Skor": s_avpu})

    # 7. Suhu Tubuh
    if suhu <= 35.0:
        s_suhu, rule_suhu = 3, "≤ 35.0°C (Skor 3 - Merah)"
        skor_merah = True
    elif suhu >= 39.1:
        s_suhu, rule_suhu = 2, "≥ 39.1°C (Skor 2)"
    elif (35.1 <= suhu <= 36.0) or (38.1 <= suhu <= 39.0):
        s_suhu, rule_suhu = 1, "35.1–36.0 atau 38.1–39.0°C (Skor 1)"
    else:
        s_suhu, rule_suhu = 0, "36.1–38.0°C (Normal)"
    skor += s_suhu
    rincian.append({"Parameter": "Suhu Tubuh", "Nilai": f"{suhu:.1f}°C", "Acuan Terpenuhi": rule_suhu, "Sub-Skor": s_suhu})

    # Deteksi kondisi Flatline / Henti Jantung
    is_flatline = (
        skor >= 15
        and spo2 <= 83
        and sbp <= 85
        and (hr <= 38 or hr >= 145)
        and avpu_terganggu
    )

    if is_flatline:
        kelas = "FLATLINE / HENTI JANTUNG"
    elif skor >= 7 or suhu >= 41.0 or spo2 < 90:
        kelas = "TINGGI"
    elif 5 <= skor <= 6:
        kelas = "SEDANG"
    elif skor_merah or suhu >= 39.1:
        kelas = "RENDAH-SEDANG"
    elif 1 <= skor <= 4:
        kelas = "RENDAH"
    else:
        kelas = "NOL"

    return skor, kelas, is_flatline, rincian

# ==============================================================================
# 3. PROPOSITIONAL LOGIC (ALARM) & MULTI-BED FIRST-ORDER LOGIC (DISPATCHER)
# ==============================================================================
def evaluasi_propositional_alarm(kelas, tombol_darurat, is_flatline):
    P = (kelas in ["TINGGI", "FLATLINE / HENTI JANTUNG"])
    Q = (kelas == "SEDANG")
    R = (kelas == "RENDAH-SEDANG")
    E = tombol_darurat

    alarm_merah = P or E
    alarm_kuning = (Q or R) and (not P) and (not E)
    alarm_hijau = (not alarm_merah) and (not alarm_kuning)

    eff_level = "FLATLINE" if is_flatline else ("TINGGI" if E else kelas)
    return alarm_merah, alarm_kuning, alarm_hijau, eff_level, {"P": P, "Q": Q, "R": R, "E": E}

def fol_dispatcher_multi(hasil_pasien_list):
    pool_spesialis = ["Dr. Dedi (Sp.An)", "Dr. Budi (Sp.JP)"]
    pool_umum = ["Dr. Andi (Umum)", "Dr. Citra (Umum)"]
    pool_perawat = ["Ners Sari (ICU)", "Ners Rina (IGD)", "Ners Maya (ICU)", "Ners Dona (Ward)"]
    pool_alat = ["Ventilator A + Defib-1", "Ventilator B + Defib-2", "Infusion Pump", "O2 Concentrator"]

    prioritas_map = {"FLATLINE": 0, "TINGGI": 1, "SEDANG": 2, "RENDAH-SEDANG": 3, "RENDAH": 4, "NOL": 5}
    urut_bed = sorted(hasil_pasien_list, key=lambda p: (prioritas_map.get(p["eff_lvl"], 5), -p["skor_n2"]))

    penugasan = {}
    for p in urut_bed:
        bed_id = p["bed_id"]
        lvl = p["eff_lvl"]
        if lvl == "FLATLINE":
            dok = pool_spesialis.pop(0) if pool_spesialis else (pool_umum.pop(0) if pool_umum else "Tim Code Blue")
            nrs = pool_perawat.pop(0) if pool_perawat else "Perawat Jaga"
            alat = pool_alat.pop(0) if pool_alat else "Defibrillator Cadangan"
            penugasan[bed_id] = {
                "aturan": "A0 (Terminal Flatline)",
                "teks": f"💀 CODE BLUE ASYSTOLE (A0): {dok} + {nrs} | {alat}",
                "petugas": f"👨‍⚕️ {dok} & 👩‍⚕️ {nrs}",
                "aksi": "RJP/CPR & Defibrillator 200J!"
            }
        elif lvl == "TINGGI":
            dok = pool_spesialis.pop(0) if pool_spesialis else (pool_umum.pop(0) if pool_umum else "Tim Code Blue")
            nrs = pool_perawat.pop(0) if pool_perawat else "Perawat Jaga"
            alat = pool_alat.pop(0) if pool_alat else "Ventilator Mobile"
            penugasan[bed_id] = {
                "aturan": "A1 (Darurat Code Blue)",
                "teks": f"🚨 DARURAT (A1): {dok} + {nrs} | {alat}",
                "petugas": f"👨‍⚕️ {dok} & 👩‍⚕️ {nrs}",
                "aksi": "Penanganan intensif segera!"
            }
        elif lvl in ["SEDANG", "RENDAH-SEDANG"] or p["pred_knn"] == 1:
            dok = pool_umum.pop(0) if pool_umum else "Dr. Jaga (On-Call)"
            nrs = pool_perawat.pop(0) if pool_perawat else "Perawat Jaga"
            penugasan[bed_id] = {
                "aturan": "A2 (Observasi Ketat / Prediksi Risiko KNN)",
                "teks": f"⚠️ OBSERVASI KETAT (A2): {dok} + {nrs}",
                "petugas": f"👩‍⚕️ {nrs} (Koord: {dok})",
                "aksi": "Cek tanda vital & evaluasi berkala"
            }
        else:
            nrs = pool_perawat.pop(0) if pool_perawat else "Perawat Shift"
            penugasan[bed_id] = {
                "aturan": "A4 (Pantauan Rutin Stabil)",
                "teks": f"✅ PANTAUAN RUTIN (A4): {nrs}",
                "petugas": f"👩‍⚕️ {nrs}",
                "aksi": "Kondisi pasien terpantau stabil"
            }
    return penugasan

# ==============================================================================
# 4. KOMPONEN HTML/CSS/JS: BANGSAL ICU 4 PASIEN & TELEMETRI AUDIO REAL-TIME
# ==============================================================================
def render_animasi_icu_4bed(hasil_pasien_list, penugasan_fol, aktifkan_suara):
    ada_flatline = any(p["is_flatline"] for p in hasil_pasien_list)
    ada_merah = any(p["a_merah"] for p in hasil_pasien_list)
    ada_kuning = any(p["a_kuning"] or p["pred_knn"] == 1 for p in hasil_pasien_list)

    if ada_flatline:
        global_mode = "FLATLINE"
        room_border = "#dc2626"
        siren_banner = "💀 DARURAT TERMINAL: TERDETEKSI FLATLINE / ASYSTOLE (1000 Hz)"
        min_hr = 60
    elif ada_merah:
        global_mode = "MERAH"
        room_border = "#ef4444"
        siren_banner = "🚨 CODE BLUE AKTIF: PASIEN KRITIS MEMBUTUHKAN TINDAKAN SEGERA (2000 Hz)"
        min_hr = max([p["hr"] for p in hasil_pasien_list if p["a_merah"]], default=120)
    elif ada_kuning:
        global_mode = "KUNING"
        room_border = "#f59e0b"
        siren_banner = "⚠️ PERINGATAN DINI: PASIEN DALAM ZONA WASPADA (1500 Hz)"
        min_hr = 95
    else:
        global_mode = "HIJAU"
        room_border = "#10b981"
        siren_banner = "✅ BANGSAL ICU NORMAL: KEEMPAT PASIEN TERPANTAU STABIL"
        min_hr = int(np.mean([p["hr"] for p in hasil_pasien_list]))

    bed_cards_html = ""
    for p in hasil_pasien_list:
        bid = p["bed_id"]
        fol_info = penugasan_fol[bid]
        hr_dur = round(60.0 / max(p["hr"], 30), 2)
        rr_dur = round(60.0 / max(p["rr"], 6), 2)

        if p["is_flatline"]:
            card_cls = "bed-flatline"
            badge_txt = "💀 FLATLINE"
            badge_bg = "#991b1b"
            wajah = "😵"
            ekg_txt = "---------- FLATLINE ----------"
            ekg_col = "#ef4444"
            hr_txt = "0 bpm"
            rr_txt = "0 /mnt (APNEA)"
            blanket_bg = "linear-gradient(90deg, #64748b, #475569)"
            chest_anim = "none"
            heart_anim = "none"
            medic_anim = "cprPump 0.4s infinite alternate"
        elif p["a_merah"]:
            card_cls = "bed-merah"
            badge_txt = "🚨 CODE BLUE"
            badge_bg = "#dc2626"
            wajah = "🥵" if p["suhu"] >= 38.5 else "😱"
            ekg_txt = "_/\\_/\\_/\\_/\\_/\\_"
            ekg_col = "#f87171"
            hr_txt = f"{p['hr']} bpm"
            rr_txt = f"{p['rr']} /mnt"
            blanket_bg = "linear-gradient(90deg, #ef4444, #b91c1c)"
            chest_anim = f"breathe {rr_dur}s infinite ease-in-out"
            heart_anim = f"heartbeat {hr_dur}s infinite"
            medic_anim = "runBounce 0.35s infinite alternate"
        elif p["a_kuning"] or p["pred_knn"] == 1:
            card_cls = "bed-kuning"
            badge_txt = "⚠️ WASPADA"
            badge_bg = "#d97706"
            wajah = "😰"
            ekg_txt = "__/\\__/\\__/\\__/\\__"
            ekg_col = "#fbbf24"
            hr_txt = f"{p['hr']} bpm"
            rr_txt = f"{p['rr']} /mnt"
            blanket_bg = "linear-gradient(90deg, #f59e0b, #b45309)"
            chest_anim = f"breathe {rr_dur}s infinite ease-in-out"
            heart_anim = f"heartbeat {hr_dur}s infinite"
            medic_anim = "walkSway 0.8s infinite alternate"
        else:
            card_cls = "bed-hijau"
            badge_txt = "✅ STABIL"
            badge_bg = "#059669"
            wajah = "😴"
            ekg_txt = "___/\\___/\\___/\\___"
            ekg_col = "#10b981"
            hr_txt = f"{p['hr']} bpm"
            rr_txt = f"{p['rr']} /mnt"
            blanket_bg = "linear-gradient(90deg, #38bdf8, #0284c7)"
            chest_anim = f"breathe {rr_dur}s infinite ease-in-out"
            heart_anim = f"heartbeat {hr_dur}s infinite"
            medic_anim = "none"

        bed_cards_html += f"""
        <div class="bed-card {card_cls}">
            <div class="bed-header">
                <span class="bed-title">🛏️ {bid} — {p['nama']}</span>
                <span class="bed-badge" style="background:{badge_bg};">{badge_txt}</span>
            </div>
            <div class="bed-body">
                <div class="mini-monitor">
                    <div class="ekg-strip" style="color:{ekg_col};">{ekg_txt}</div>
                    <div class="vital-grid">
                        <span><b style="display:inline-block; animation:{heart_anim};">❤️</b> {hr_txt}</span>
                        <span><b style="display:inline-block; animation:{chest_anim};">🫁</b> {rr_txt}</span>
                        <span>🩸 SpO2: <b>{p['spo2']}%</b></span>
                        <span>🌡️ <b>{p['suhu']:.1f}°C</b></span>
                        <span>💪 SBP: <b>{p['sbp']}</b></span>
                        <span>📊 NEWS2: <b>{p['skor_n2']}</b></span>
                    </div>
                </div>
                <div class="patient-visual">
                    <div class="bed-graphic">
                        <div class="headboard"></div>
                        <div class="pillow"></div>
                        <div class="face">{wajah}</div>
                        <div class="blanket" style="background:{blanket_bg}; animation:{chest_anim};"></div>
                        <div class="mattress"></div>
                    </div>
                    <div class="staff-box" style="animation:{medic_anim};">
                        <div class="staff-role">{fol_info['petugas']}</div>
                        <div class="staff-action">💬 {fol_info['aksi']}</div>
                    </div>
                </div>
            </div>
        </div>
        """

    sound_init_js = "true" if aktifkan_suara else "false"

    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        * { box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; user-select: none; }
        body { margin: 0; padding: 0; background: transparent; }
        .ward-container {
            width: 100%;
            padding: 14px;
            border-radius: 16px;
            border: 3px solid __ROOM_BORDER__;
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
            box-shadow: 0 10px 25px rgba(0,0,0,0.45);
        }
        .top-hud {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            padding-bottom: 10px;
            border-bottom: 1px solid #334155;
        }
        .siren-banner {
            padding: 6px 14px;
            border-radius: 20px;
            font-weight: 700;
            font-size: 13px;
            color: #ffffff;
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(255,255,255,0.22);
        }
        .sound-btn {
            background: #059669;
            color: white;
            border: none;
            padding: 7px 14px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 700;
            cursor: pointer;
        }
        .sound-btn.muted { background: #dc2626; }

        .beds-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
        }
        .bed-card {
            background: #0b1120;
            border-radius: 12px;
            padding: 10px 12px;
            border: 2px solid #334155;
            transition: all 0.3s ease;
        }
        .bed-hijau { border-color: #10b981; }
        .bed-kuning { border-color: #f59e0b; }
        .bed-merah { border-color: #ef4444; animation: flashRed 0.7s infinite alternate; }
        .bed-flatline { border-color: #dc2626; background: #2a0808; animation: flashFlatline 0.9s infinite alternate; }

        @keyframes flashRed {
            0% { box-shadow: inset 0 0 8px rgba(239,68,68,0.2); }
            100% { box-shadow: inset 0 0 28px rgba(239,68,68,0.7); }
        }
        @keyframes flashFlatline {
            0% { box-shadow: inset 0 0 15px rgba(220,38,38,0.45); }
            100% { box-shadow: inset 0 0 42px rgba(220,38,38,0.95); }
        }

        .bed-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .bed-title {
            color: #f8fafc;
            font-weight: 700;
            font-size: 13px;
        }
        .bed-badge {
            color: white;
            font-size: 11px;
            font-weight: 800;
            padding: 3px 9px;
            border-radius: 12px;
        }
        .bed-body {
            display: grid;
            grid-template-columns: 1.15fr 1fr;
            gap: 10px;
            align-items: center;
        }
        .mini-monitor {
            background: #020617;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 7px 9px;
            color: #e2e8f0;
            font-family: monospace;
        }
        .ekg-strip {
            font-weight: bold;
            font-size: 11px;
            text-align: center;
            border-bottom: 1px solid #1e293b;
            padding-bottom: 3px;
            margin-bottom: 5px;
            letter-spacing: 0.5px;
        }
        .vital-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 4px;
            font-size: 11.5px;
        }
        .patient-visual {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }
        .bed-graphic {
            position: relative;
            width: 155px;
            height: 58px;
        }
        .headboard {
            position: absolute;
            left: 4px;
            bottom: 8px;
            width: 8px;
            height: 42px;
            background: #64748b;
            border-radius: 3px;
        }
        .pillow {
            position: absolute;
            left: 14px;
            bottom: 18px;
            width: 30px;
            height: 11px;
            background: #f8fafc;
            border-radius: 6px;
        }
        .face {
            position: absolute;
            left: 15px;
            bottom: 24px;
            font-size: 25px;
            z-index: 3;
        }
        .blanket {
            position: absolute;
            left: 44px;
            bottom: 18px;
            width: 100px;
            height: 22px;
            border-radius: 8px 12px 2px 2px;
            transform-origin: bottom center;
        }
        .mattress {
            position: absolute;
            left: 4px;
            bottom: 4px;
            width: 146px;
            height: 14px;
            background: #475569;
            border-radius: 4px;
            border-top: 3px solid #cbd5e1;
        }
        .staff-box {
            width: 100%;
            background: #1e293b;
            border: 1px solid #475569;
            border-radius: 8px;
            padding: 4px 8px;
            text-align: center;
        }
        .staff-role {
            color: #38bdf8;
            font-size: 11px;
            font-weight: 700;
        }
        .staff-action {
            color: #f8fafc;
            font-size: 10.5px;
            margin-top: 2px;
        }

        @keyframes heartbeat {
            0%, 100% { transform: scale(1); }
            30% { transform: scale(1.35); }
        }
        @keyframes breathe {
            0%, 100% { transform: scaleY(1); }
            50% { transform: scaleY(1.22); }
        }
        @keyframes runBounce {
            0% { transform: translateY(0px); }
            100% { transform: translateY(-4px); }
        }
        @keyframes cprPump {
            0% { transform: scale(1); }
            100% { transform: scale(0.95); }
        }
        @keyframes walkSway {
            0% { transform: rotate(-1.5deg); }
            100% { transform: rotate(1.5deg); }
        }
    </style>
    </head>
    <body>
        <div class="ward-container">
            <div class="top-hud">
                <div class="siren-banner">__SIREN_BANNER__</div>
                <button id="soundToggleBtn" class="sound-btn" onclick="toggleAudio()">🔊 Audio Aktif (Klik Jika Mute)</button>
            </div>
            <div class="beds-grid">
                __BED_CARDS__
            </div>
        </div>

        <script>
            let soundEnabled = __SOUND_INIT__;
            const currentMode = "__GLOBAL_MODE__";
            const currentHR = __MIN_HR__;
            let audioCtx = null;
            let alarmTimer = null;
            let flatlineOsc = null;

            function initAudio() {
                if (!audioCtx) {
                    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                }
                if (audioCtx.state === 'suspended') {
                    audioCtx.resume();
                }
            }

            function stopAllSounds() {
                if (alarmTimer) { clearInterval(alarmTimer); alarmTimer = null; }
                if (flatlineOsc) {
                    try { flatlineOsc.stop(); flatlineOsc.disconnect(); } catch(e) {}
                    flatlineOsc = null;
                }
            }

            function playBeep(freq, durationMs, type = 'sine', volume = 0.14) {
                if (!soundEnabled) return;
                try {
                    initAudio();
                    const osc = audioCtx.createOscillator();
                    const gain = audioCtx.createGain();
                    osc.type = type;
                    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
                    gain.gain.setValueAtTime(volume, audioCtx.currentTime);
                    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + durationMs / 1000);
                    osc.connect(gain);
                    gain.connect(audioCtx.destination);
                    osc.start();
                    osc.stop(audioCtx.currentTime + durationMs / 1000);
                } catch (e) {}
            }

            function startFlatlineTone() {
                if (!soundEnabled) return;
                try {
                    initAudio();
                    stopAllSounds();
                    const osc = audioCtx.createOscillator();
                    const gain = audioCtx.createGain();
                    osc.type = 'sine';
                    osc.frequency.setValueAtTime(1000, audioCtx.currentTime);
                    gain.gain.setValueAtTime(0.16, audioCtx.currentTime);
                    osc.connect(gain);
                    gain.connect(audioCtx.destination);
                    osc.start();
                    flatlineOsc = osc;
                } catch (e) {}
            }

            function startTelemetryAudio() {
                stopAllSounds();
                if (!soundEnabled) return;
                if (currentMode === "FLATLINE") {
                    startFlatlineTone();
                } else if (currentMode === "MERAH") {
                    playBeep(2000, 170, 'square', 0.16);
                    alarmTimer = setInterval(() => {
                        playBeep(2000, 150, 'square', 0.16);
                        setTimeout(() => playBeep(1600, 120, 'square', 0.13), 200);
                    }, 460);
                } else if (currentMode === "KUNING") {
                    playBeep(1500, 140, 'triangle', 0.14);
                    alarmTimer = setInterval(() => {
                        playBeep(1500, 140, 'triangle', 0.14);
                    }, 1100);
                } else {
                    const intervalMs = Math.max(450, Math.round(60000 / Math.max(currentHR, 45)));
                    alarmTimer = setInterval(() => {
                        playBeep(880, 70, 'sine', 0.06);
                    }, intervalMs);
                }
            }

            function toggleAudio() {
                soundEnabled = !soundEnabled;
                const btn = document.getElementById('soundToggleBtn');
                if (soundEnabled) {
                    initAudio();
                    btn.textContent = "🔊 Audio Aktif";
                    btn.classList.remove("muted");
                    startTelemetryAudio();
                } else {
                    btn.textContent = "🔇 Audio Mute";
                    btn.classList.add("muted");
                    stopAllSounds();
                }
            }

            window.addEventListener('load', () => {
                if (!soundEnabled) {
                    const btn = document.getElementById('soundToggleBtn');
                    btn.textContent = "🔇 Audio Mute";
                    btn.classList.add("muted");
                } else {
                    startTelemetryAudio();
                }
            });
            document.body.addEventListener('click', () => {
                if (soundEnabled && (!audioCtx || audioCtx.state === 'suspended')) {
                    startTelemetryAudio();
                }
            }, { once: true });
        </script>
    </body>
    </html>
    """

    final_html = (
        html_template
        .replace("__ROOM_BORDER__", room_border)
        .replace("__SIREN_BANNER__", siren_banner)
        .replace("__BED_CARDS__", bed_cards_html)
        .replace("__SOUND_INIT__", sound_init_js)
        .replace("__GLOBAL_MODE__", global_mode)
        .replace("__MIN_HR__", str(min_hr))
    )
    components.html(final_html, height=445)

# ==============================================================================
# 5. SIDEBAR KONTROL 4 PASIEN AKTIF (BED-01 S.D. BED-04)
# ==============================================================================
st.sidebar.header("🎛️ Kontrol 4 Pasien Aktif (Bed-01 – Bed-04)")
aktifkan_suara = st.sidebar.toggle("🔊 Aktifkan Efek Suara Buzzer & EKG", value=True)
mode_animasi = st.sidebar.button("▶️ Jalankan Animasi Simulasi 4 Pasien")

default_pasien = [
    {"id": "Bed-01", "nama": "Pasien A (Stabil)",   "suhu": 36.8, "hr": 82,  "spo2": 98, "sbp": 120, "rr": 16, "o2": False, "avpu": False, "darurat": False},
    {"id": "Bed-02", "nama": "Pasien B (Waspada)",  "suhu": 38.3, "hr": 106, "spo2": 95, "sbp": 110, "rr": 20, "o2": False, "avpu": False, "darurat": False},
    {"id": "Bed-03", "nama": "Pasien C (Sedang)",   "suhu": 38.4, "hr": 114, "spo2": 94, "sbp": 108, "rr": 20, "o2": False, "avpu": False, "darurat": False},
    {"id": "Bed-04", "nama": "Pasien D (Kritis)",   "suhu": 39.4, "hr": 135, "spo2": 88, "sbp": 88,  "rr": 26, "o2": True,  "avpu": True,  "darurat": False},
]

tabs_bed = st.sidebar.tabs(["Bed-01", "Bed-02", "Bed-03", "Bed-04"])
input_4_pasien = []

for idx, tab in enumerate(tabs_bed):
    dp = default_pasien[idx]
    with tab:
        st.markdown(f"**Pengaturan {dp['id']} — {dp['nama']}**")
        suhu_v = st.slider("Suhu (°C)", 34.0, 42.0, dp["suhu"], 0.1, key=f"suhu_{idx}")
        hr_v = st.slider("Heart Rate (bpm)", 35, 150, dp["hr"], key=f"hr_{idx}")
        spo2_v = st.slider("SpO2 (%)", 80, 100, dp["spo2"], key=f"spo2_{idx}")
        sbp_v = st.slider("SBP (mmHg)", 80, 230, dp["sbp"], key=f"sbp_{idx}")
        rr_v = st.slider("RR (/menit)", 6, 35, dp["rr"], key=f"rr_{idx}")
        o2_v = st.checkbox("Oksigen Tambahan", value=dp["o2"], key=f"o2_{idx}")
        avpu_v = st.checkbox("Kesadaran Terganggu (V/P/U)", value=dp["avpu"], key=f"avpu_{idx}")
        darurat_v = st.checkbox("🚨 Tombol Darurat (Code Blue)", value=dp["darurat"], key=f"darurat_{idx}")

        input_4_pasien.append({
            "bed_id": dp["id"], "nama": dp["nama"],
            "suhu": suhu_v, "hr": hr_v, "spo2": spo2_v, "sbp": sbp_v, "rr": rr_v,
            "o2": o2_v, "avpu": avpu_v, "darurat": darurat_v
        })

skenario_frames = [input_4_pasien]
if mode_animasi:
    skenario_frames = [
        [
            {"bed_id": "Bed-01", "nama": "Pasien A", "suhu": 36.8, "hr": 80, "spo2": 98, "sbp": 120, "rr": 16, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-02", "nama": "Pasien B", "suhu": 37.0, "hr": 84, "spo2": 97, "sbp": 118, "rr": 17, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-03", "nama": "Pasien C", "suhu": 36.9, "hr": 78, "spo2": 99, "sbp": 122, "rr": 15, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-04", "nama": "Pasien D", "suhu": 37.1, "hr": 86, "spo2": 97, "sbp": 116, "rr": 18, "o2": False, "avpu": False, "darurat": False},
        ],
        [
            {"bed_id": "Bed-01", "nama": "Pasien A", "suhu": 36.9, "hr": 82,  "spo2": 98, "sbp": 120, "rr": 16, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-02", "nama": "Pasien B", "suhu": 38.3, "hr": 106, "spo2": 95, "sbp": 110, "rr": 20, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-03", "nama": "Pasien C", "suhu": 37.2, "hr": 88,  "spo2": 96, "sbp": 115, "rr": 18, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-04", "nama": "Pasien D", "suhu": 38.4, "hr": 114, "spo2": 94, "sbp": 108, "rr": 20, "o2": False, "avpu": False, "darurat": False},
        ],
        [
            {"bed_id": "Bed-01", "nama": "Pasien A", "suhu": 37.0, "hr": 84,  "spo2": 98, "sbp": 118, "rr": 16, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-02", "nama": "Pasien B", "suhu": 38.4, "hr": 114, "spo2": 94, "sbp": 108, "rr": 20, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-03", "nama": "Pasien C", "suhu": 38.3, "hr": 106, "spo2": 95, "sbp": 110, "rr": 20, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-04", "nama": "Pasien D", "suhu": 39.4, "hr": 135, "spo2": 88, "sbp": 88,  "rr": 26, "o2": True,  "avpu": True,  "darurat": False},
        ],
        [
            {"bed_id": "Bed-01", "nama": "Pasien A", "suhu": 37.0, "hr": 82,  "spo2": 98, "sbp": 120, "rr": 16, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-02", "nama": "Pasien B", "suhu": 39.4, "hr": 134, "spo2": 88, "sbp": 88,  "rr": 26, "o2": True,  "avpu": True,  "darurat": False},
            {"bed_id": "Bed-03", "nama": "Pasien C", "suhu": 38.4, "hr": 114, "spo2": 94, "sbp": 108, "rr": 20, "o2": False, "avpu": False, "darurat": False},
            {"bed_id": "Bed-04", "nama": "Pasien D", "suhu": 34.5, "hr": 35,  "spo2": 80, "sbp": 80,  "rr": 6,  "o2": True,  "avpu": True,  "darurat": True},
        ],
    ]

dashboard_placeholder = st.empty()

for step_idx, frame_pasien in enumerate(skenario_frames):
    with dashboard_placeholder.container():
        if mode_animasi:
            st.info(f"🔄 **Mode Animasi 4 Pasien Berjalan — Tahap {step_idx+1} dari {len(skenario_frames)}** (Simulasi perubahan klinis 4 bed secara simultan)")

        hasil_4_pasien = []
        for p in frame_pasien:
            vektor_uji = np.array([p["suhu"], p["hr"], p["spo2"], p["sbp"], p["rr"]])
            pred_knn = knn_model.predict([vektor_uji])[0]
            prob_knn = knn_model.predict_proba([vektor_uji])[0][1] * 100
            skor_n2, kelas_n2, is_flatline, rincian_n2 = hitung_news2(
                p["suhu"], p["hr"], p["spo2"], p["sbp"], p["rr"], p["o2"], p["avpu"]
            )
            a_merah, a_kuning, a_hijau, eff_lvl, prop_vars = evaluasi_propositional_alarm(
                kelas_n2, p["darurat"], is_flatline
            )

            hasil_4_pasien.append({
                **p,
                "vektor_uji": vektor_uji,
                "pred_knn": pred_knn,
                "prob_knn": prob_knn,
                "skor_n2": skor_n2,
                "kelas_n2": kelas_n2,
                "is_flatline": is_flatline,
                "rincian_n2": rincian_n2,
                "a_merah": a_merah,
                "a_kuning": a_kuning,
                "a_hijau": a_hijau,
                "eff_lvl": eff_lvl,
                "prop_vars": prop_vars,
            })

        penugasan_fol = fol_dispatcher_multi(hasil_4_pasien)

        # BARIS 1: KARTU RINGKASAN 4 PASIEN AKTIF
        st.subheader("📊 Evaluasi AI Real-Time per Pasien (Bed-01 s.d. Bed-04)")
        cols_4 = st.columns(4)
        for idx, p in enumerate(hasil_4_pasien):
            with cols_4[idx]:
                st.markdown(f"#### 🛏️ {p['bed_id']}")
                st.metric(
                    label=f"Kelas Klinis: {p['kelas_n2']}",
                    value=f"NEWS2: {p['skor_n2']}/20",
                    delta="💀 FLATLINE" if p["is_flatline"] else f"KNN Risiko: {p['prob_knn']:.0f}%",
                    delta_color="inverse" if (p["is_flatline"] or p["pred_knn"] == 1) else "normal"
                )
                if p["is_flatline"]:
                    st.error("💀 **FLATLINE / ASYSTOLE**")
                elif p["a_merah"]:
                    st.error("🔴 **ALARM MERAH (CODE BLUE)**")
                elif p["a_kuning"]:
                    st.warning("🟡 **ALARM KUNING (WARNING)**")
                else:
                    st.success("🟢 **ALARM HIJAU (NORMAL)**")
                st.caption(penugasan_fol[p["bed_id"]]["teks"])

        # BARIS 2: VISUALISASI BANGSAL ICU 4 PASIEN & TELEMETRI AUDIO
        st.subheader("🎬 Simulasi Visual Bangsal ICU 4 Bed & Telemetri Audio Real-Time")
        render_animasi_icu_4bed(hasil_4_pasien, penugasan_fol, aktifkan_suara)

        # BARIS 3: K-MEANS BANGSAL ICU (12 BED) & TABEL STATUS BANGSAL
        col_kiri, col_kanan = st.columns([1.3, 1])

        with col_kiri:
            st.subheader("🛏️ Zonasi & Beban Perawat Bangsal ICU (K-Means Clustering)")
            n2_aktif = np.array([p["skor_n2"] for p in hasil_4_pasien], dtype=float)
            hr_aktif = np.array([p["hr"] for p in hasil_4_pasien], dtype=float)

            n2_lain = np.array([1.0, 2.0, 5.0, 6.0, 13.0, 16.0, 1.0, 6.0])
            hr_lain = np.array([76,  84,  110, 118, 132,  140,  74,  114], dtype=float)

            semua_n2 = np.concatenate([n2_aktif, n2_lain])
            semua_hr = np.concatenate([hr_aktif, hr_lain])
            nama_bed = [f"Bed-{i+1:02d}" for i in range(12)]

            fitur_klaster = np.column_stack([semua_n2, semua_hr])
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            label_klaster = kmeans.fit_predict(fitur_klaster)

            urutan_pusat = np.argsort(kmeans.cluster_centers_[:, 0])
            mapping_klaster = {
                urutan_pusat[0]: "Stabil (1 Perawat : 4 Bed)",
                urutan_pusat[1]: "Observasi Ketat (1 Perawat : 2 Bed)",
                urutan_pusat[2]: "Kritis / Intensif (1 Perawat : 1 Bed)"
            }
            warna_klaster = {urutan_pusat[0]: "green", urutan_pusat[1]: "orange", urutan_pusat[2]: "red"}

            fig1, ax1 = plt.subplots(figsize=(7, 4.3))
            for k in range(3):
                idx_k = (label_klaster == k)
                ax1.scatter(semua_n2[idx_k], semua_hr[idx_k], c=warna_klaster[k], label=mapping_klaster[k], s=85, alpha=0.75)

            ax1.scatter(n2_aktif, hr_aktif, c='blue', marker='*', s=280, edgecolor='black', zorder=10, label='Bed-01 s.d. Bed-04 (Pasien Aktif)')
            for i, txt in enumerate(nama_bed):
                weight = "bold" if i < 4 else "normal"
                ax1.annotate(txt, (semua_n2[i] + 0.35, semua_hr[i] + 1), fontsize=8, fontweight=weight)

            ax1.set_xlabel("Skor Total NEWS2 (0 - 20)")
            ax1.set_ylabel("Denyut Jantung / HR (bpm)")
            ax1.set_title("Peta Klaster 12 Bed Bangsal ICU (K-Means)")
            ax1.set_xlim(-1, 21.5)
            ax1.legend(loc="upper left", fontsize=7.5)
            ax1.grid(True, linestyle='--', alpha=0.5)
            st.pyplot(fig1)
            plt.close(fig1)

        with col_kanan:
            st.subheader("📋 Rekap Zonasi 12 Bed Bangsal ICU")
            klaster_teks = [mapping_klaster[c].split(" (")[0] for c in label_klaster]
            rasio_teks = [mapping_klaster[c].split("(")[1].replace(")", "") for c in label_klaster]

            df_bangsal = pd.DataFrame({
                "Bed": nama_bed,
                "Status": ["AKTIF" if i < 4 else "Standby" for i in range(12)],
                "Skor NEWS2": semua_n2.astype(int),
                "HR (bpm)": semua_hr.astype(int),
                "Klaster K-Means": klaster_teks,
                "Rasio Perawat": rasio_teks
            })
            st.dataframe(df_bangsal, height=365, hide_index=True)

        # ======================================================================
        # BARIS 4: PANEL PERHITUNGAN MATEMATIS LENGKAP (4 PILAR AI)
        # ======================================================================
        st.markdown("---")
        st.subheader("🧮 Rincian Perhitungan Matematis Step-by-Step & Tabel Acuan Skor (4 Pilar)")
        pilih_bed_hitung = st.selectbox(
            "Pilih Pasien Aktif untuk Melihat Proses Perhitungan Lengkap dari Awal sampai Akhir:",
            options=[0, 1, 2, 3],
            format_func=lambda i: f"{hasil_4_pasien[i]['bed_id']} — {hasil_4_pasien[i]['nama']} (NEWS2: {hasil_4_pasien[i]['skor_n2']}/20, KNN Risiko: {hasil_4_pasien[i]['prob_knn']:.0f}%)",
            index=1
        )
        ps = hasil_4_pasien[pilih_bed_hitung]

        tab_calc1, tab_calc2, tab_calc3, tab_calc4 = st.tabs([
            "1️⃣ Pilar 1: Skor NEWS2 & Acuan",
            "2️⃣ Pilar 2: Prediksi KNN (k=5)",
            "3️⃣ Pilar 3: Zonasi K-Means (k=3)",
            "4️⃣ Pilar 4: Logika Proposisional & FOL"
        ])

        # TAB 1: NEWS2 & TABEL ACUAN BAKU
        with tab_calc1:
            c1_a, c1_b = st.columns([1.15, 1])
            with c1_a:
                st.markdown(f"**Breakdown Sub-Skor NEWS2 untuk {ps['bed_id']}:**")
                df_n2_detail = pd.DataFrame(ps["rincian_n2"])
                st.dataframe(df_n2_detail, hide_index=True)
                st.success(f"**Total Skor NEWS2 = {ps['skor_n2']} / 20** $\\rightarrow$ Kategori Klinis: **`{ps['kelas_n2']}`**")
            with c1_b:
                st.markdown("**Tabel Acuan Standar Penilaian NEWS2:**")
                df_acuan_n2 = pd.DataFrame([
                    {"Parameter": "RR (/mnt)", "Skor 3": "≤8 atau ≥25", "Skor 2": "21–24", "Skor 1": "9–11", "Skor 0": "12–20"},
                    {"Parameter": "SpO2 (%)", "Skor 3": "≤91", "Skor 2": "92–93", "Skor 1": "94–95", "Skor 0": "≥96"},
                    {"Parameter": "O2 Tambahan", "Skor 3": "-", "Skor 2": "Ya", "Skor 1": "-", "Skor 0": "Tidak"},
                    {"Parameter": "SBP (mmHg)", "Skor 3": "≤90 atau ≥220", "Skor 2": "91–100", "Skor 1": "101–110", "Skor 0": "111–219"},
                    {"Parameter": "HR (bpm)", "Skor 3": "≤40 atau ≥131", "Skor 2": "111–130", "Skor 1": "41–50 / 91–110", "Skor 0": "51–90"},
                    {"Parameter": "Kesadaran", "Skor 3": "V / P / U", "Skor 2": "-", "Skor 1": "-", "Skor 0": "Alert"},
                    {"Parameter": "Suhu (°C)", "Skor 3": "≤35.0", "Skor 2": "≥39.1", "Skor 1": "35.1–36 / 38.1–39", "Skor 0": "36.1–38.0"},
                ])
                st.dataframe(df_acuan_n2, hide_index=True)

        # TAB 2: PERHITUNGAN KNN
        with tab_calc2:
            st.markdown("**Rumus Jarak Euclidean & Majority Voting ($k = 5$):**")
            st.latex(r"d(U, D_i) = \sqrt{(T_U - T_i)^2 + (HR_U - HR_i)^2 + (SpO2_U - SpO2_i)^2 + (SBP_U - SBP_i)^2 + (RR_U - RR_i)^2}")
            dists_knn = np.linalg.norm(X_train_knn - ps["vektor_uji"], axis=1)
            idx_top5 = np.argsort(dists_knn)[:5]
            rows_knn = []
            for rank, idx_d in enumerate(idx_top5, start=1):
                d_row = X_train_knn[idx_d]
                rows_knn.append({
                    "Peringkat": f"Tetangga #{rank}",
                    "ID Riwayat": f"Data-{idx_d+1:03d}",
                    "Suhu (°C)": round(float(d_row[0]), 1),
                    "HR (bpm)": int(d_row[1]),
                    "SpO2 (%)": int(d_row[2]),
                    "SBP (mmHg)": int(d_row[3]),
                    "RR (/mnt)": int(d_row[4]),
                    "Jarak Euclidean (d)": round(float(dists_knn[idx_d]), 3),
                    "Kelas Riwayat": "1 (Berisiko)" if y_train_knn[idx_d] == 1 else "0 (Stabil)"
                })
            st.dataframe(pd.DataFrame(rows_knn), hide_index=True)
            suara_risiko = int(np.sum(y_train_knn[idx_top5]))
            st.info(
                f"**Hasil Voting 5 Tetangga Terdekat:** `{suara_risiko}` dari `5` tetangga berkelas Risiko (`1`) $\\rightarrow$ "
                f"**Probabilitas Risiko Perburukan 2 Jam = `{ps['prob_knn']:.0f}%`** (Keputusan Kelas: **`{ps['pred_knn']}`**)"
            )

        # TAB 3: PERHITUNGAN K-MEANS CLUSTERING
        with tab_calc3:
            st.markdown(f"**Koordinat Pasien {ps['bed_id']}:** $P = [\\text{{Skor NEWS2}} = {ps['skor_n2']},\\ \\text{{HR}} = {ps['hr']}]$")
            st.latex(r"d(P, C_k) = \sqrt{(\text{NEWS2}_P - \text{NEWS2}_{C_k})^2 + (\text{HR}_P - \text{HR}_{C_k})^2}")
            pusat_urut = kmeans.cluster_centers_[urutan_pusat]
            nama_zona_urut = [
                "Klaster 0: Stabil (1 Perawat : 4 Bed)",
                "Klaster 1: Observasi Ketat (1 Perawat : 2 Bed)",
                "Klaster 2: Kritis / Intensif (1 Perawat : 1 Bed)"
            ]
            titik_p = np.array([ps["skor_n2"], ps["hr"]], dtype=float)
            jarak_ke_pusat = [float(np.linalg.norm(titik_p - c)) for c in pusat_urut]
            idx_min_c = int(np.argmin(jarak_ke_pusat))

            rows_km = []
            for k_i in range(3):
                rows_km.append({
                    "Zona Klaster": nama_zona_urut[k_i],
                    "Centroid NEWS2": round(float(pusat_urut[k_i][0]), 2),
                    "Centroid HR (bpm)": round(float(pusat_urut[k_i][1]), 2),
                    "Jarak Euclidean ke Pasien": round(jarak_ke_pusat[k_i], 2),
                    "Keputusan": "✅ TERPILIH (Jarak Terpendek)" if k_i == idx_min_c else "-"
                })
            st.dataframe(pd.DataFrame(rows_km), hide_index=True)

        # TAB 4: LOGIKA PROPOSISIONAL & FOL
        with tab_calc4:
            pv = ps["prop_vars"]
            st.markdown("**1. Evaluasi Variabel Proposisional Alarm:**")
            st.write(f"- $P$ (Status Tinggi / Flatline) = `{pv['P']}` | $Q$ (Status Sedang) = `{pv['Q']}` | $R$ (Rendah-Sedang) = `{pv['R']}` | $E$ (Tombol Darurat) = `{pv['E']}`")
            st.latex(r"\text{Alarm\_Merah} = P \lor E = " + str(ps["a_merah"]) + r" \quad | \quad \text{Alarm\_Kuning} = (Q \lor R) \land \neg P \land \neg E = " + str(ps["a_kuning"]) + r" \quad | \quad \text{Alarm\_Hijau} = " + str(ps["a_hijau"]))

            st.markdown("**2. Eksekusi Aturan First-Order Logic (FOL Dispatcher):**")
            fol_p = penugasan_fol[ps["bed_id"]]
            st.info(f"**Aturan Aktif:** `{fol_p['aturan']}`\n\n**Hasil Alokasi Sumber Daya:** {fol_p['teks']}")

    if mode_animasi and step_idx < len(skenario_frames) - 1:
        time.sleep(2.5)
