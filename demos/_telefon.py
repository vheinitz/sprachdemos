"""Telefonkanal-Simulation (channel simulation) für die Demos zur Telefonstrecke.

Kette, wie ein Anruf heute typischerweise beim Erkenner ankommt:
  1. Bandbegrenzung 300–3400 Hz        (ITU-T G.712, „Telefonband“, narrowband)
  2. Abtastrate 8 kHz                  (alles über 4 kHz ist physikalisch weg)
  3. Sprachcodec, echt kodiert/dekodiert über FFmpeg (PyAV):
       G.711 μ-law/A-law (ISDN, VoIP-Standard), G.726 ADPCM (DECT), G.723.1 (alte
       VoIP-Strecken), AMR-NB (GSM/UMTS-Mobilfunk), Opus/Speex (Internettelefonie);
       G.722 als Gegenbeispiel: „HD Voice“, wideband 50–7000 Hz bei 16 kHz
  4. Paketverlust in 20-ms-Rahmen      (VoIP/RTP), wahlweise Stille oder Wiederholung des
                                        letzten Rahmens (primitive packet loss concealment)
  5. Rauschen mit Ziel-SNR              (Straße, Auto, Freisprechen)
Danach zurück auf 16 kHz, weil Whisper/Silero 16 kHz erwarten – die verlorenen Höhen
kommen dabei natürlich nicht zurück.

Referenzwerkzeug der ITU für solche Simulationen: G.191 Software Tool Library (STL).
"""
from __future__ import annotations

from dataclasses import dataclass

import av
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

SR = 16000

# Name → (FFmpeg-Encoder, Abtastrate, Bitrate oder None, Beschreibung)
CODECS = {
    "kein Codec (nur Band 8 kHz)": (None, 8000, None, "nur G.712-Band + 8 kHz, ohne Kodierung"),
    "G.711 μ-law 64 kbit/s":   ("pcm_mulaw", 8000, None, "ISDN/VoIP-Standard (Nordamerika/Japan)"),
    "G.711 A-law 64 kbit/s":   ("pcm_alaw", 8000, None, "ISDN/VoIP-Standard (Europa)"),
    "G.726 ADPCM 32 kbit/s":   ("g726", 8000, 32000, "DECT-Schnurlostelefone"),
    "G.723.1 6,3 kbit/s":      ("g723_1", 8000, 6300, "ältere VoIP-Strecken, sehr niedrige Bitrate"),
    "AMR-NB 12,2 kbit/s":      ("libopencore_amrnb", 8000, 12200, "GSM/UMTS-Mobilfunk, beste AMR-Stufe"),
    "AMR-NB 4,75 kbit/s":      ("libopencore_amrnb", 8000, 4750, "Mobilfunk bei schlechtem Empfang"),
    "Opus 8 kbit/s (NB)":      ("libopus", 8000, 8000, "Internettelefonie, schmalbandig"),
    "Speex 8 kbit/s":          ("libspeex", 8000, 8000, "ältere Internettelefonie"),
    "G.722 64 kbit/s (HD Voice)": ("g722", 16000, 64000, "wideband 50–7000 Hz – Gegenbeispiel"),
}


@dataclass
class Kanal:
    codec: str = "G.711 A-law 64 kbit/s"
    band: bool = True              # G.712-Bandpass anwenden
    verlust: float = 0.0           # Anteil verlorener 20-ms-Pakete, 0..1
    plc: bool = True               # True: letzten Rahmen wiederholen, False: Stille
    snr_db: float | None = None    # None = kein Rauschen
    seed: int = 1                  # fest → reproduzierbar


def bandpass(x: np.ndarray, sr: int, lo=300.0, hi=3400.0) -> np.ndarray:
    # Butterworth 6. Ordnung: steil genug, um den hörbaren „Telefonklang“ zu erzeugen
    sos = butter(6, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def codec_roundtrip(x: np.ndarray, sr: int, name: str) -> np.ndarray:
    """Echt kodieren und dekodieren (FFmpeg über PyAV) – hörbar und messbar wie im Netz."""
    enc_name, csr, bitrate, _ = CODECS[name]
    if enc_name is None:
        return x
    if enc_name == "g726":
        return _level(_g726_wav_roundtrip(x, csr, bitrate), x)
    enc = av.CodecContext.create(enc_name, "w")
    enc.sample_rate = csr
    enc.layout = "mono"
    enc.format = "s16"
    if bitrate:
        enc.bit_rate = bitrate
    enc.open()
    fs = enc.frame_size or 160                  # Codecs mit fester Rahmenlänge (AMR 160, G.723.1 240)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    pcm = np.pad(pcm, (0, (-len(pcm)) % fs))
    dec = av.CodecContext.create(enc_name.replace("libopencore_amrnb", "amrnb")
                                 .replace("libopus", "opus").replace("libspeex", "libspeex"), "r")
    dec.sample_rate = csr
    dec.layout = "mono"
    # Manche Decoder liefern ein anderes Format/Rate (Opus dekodiert immer mit 48 kHz float)
    rs = av.AudioResampler(format="s16", layout="mono", rate=csr)
    out = []
    pts = 0
    for i in range(0, len(pcm), fs):
        fr = av.AudioFrame.from_ndarray(pcm[None, i:i + fs], format="s16", layout="mono")
        fr.sample_rate = csr
        fr.pts = pts
        pts += fs
        for pkt in enc.encode(fr):
            for d in dec.decode(pkt):
                out += [r.to_ndarray().reshape(-1) for r in rs.resample(d)]
    for pkt in enc.encode(None):
        for d in dec.decode(pkt):
            out += [r.to_ndarray().reshape(-1) for r in rs.resample(d)]
    y = np.concatenate(out).astype(np.float32) / 32768.0 if out else np.zeros(len(x), np.float32)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
    return _level(y, x)


def _level(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Pegel angleichen: Telefonstrecken regeln den Pegel ohnehin (AGC); so vergleicht man
    # Klang/Verständlichkeit statt Lautstärke
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].astype(np.float32)
    ry, rx = np.sqrt(np.mean(y ** 2)), np.sqrt(np.mean(x ** 2))
    return y * (rx / ry) if ry > 1e-6 else y


def _g726_wav_roundtrip(x: np.ndarray, sr: int, bitrate: int) -> np.ndarray:
    """G.726 über einen WAV-Container im Speicher: Der FFmpeg-Decoder braucht
    bits_per_coded_sample, das PyAV nicht direkt setzen lässt – der WAV-Header liefert es."""
    import io
    buf = io.BytesIO()
    c = av.open(buf, "w", format="wav")
    st = c.add_stream("g726", rate=sr)
    st.layout = "mono"
    st.bit_rate = bitrate
    st.codec_context.options = {"code_size": str(bitrate // 8000)}
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    for i in range(0, len(pcm), 160):
        fr = av.AudioFrame.from_ndarray(pcm[None, i:i + 160], format="s16", layout="mono")
        fr.sample_rate = sr
        for p in st.encode(fr):
            c.mux(p)
    for p in st.encode(None):
        c.mux(p)
    c.close()
    buf.seek(0)
    r = av.open(buf)
    y = np.concatenate([f.to_ndarray().reshape(-1) for f in r.decode(audio=0)])
    return y.astype(np.float32) / 32768.0


def paketverlust(x: np.ndarray, sr: int, anteil: float, plc: bool, rng) -> tuple[np.ndarray, int]:
    if anteil <= 0:
        return x, 0
    n = int(0.02 * sr)                          # RTP-Pakete tragen meist 20 ms
    y = x.copy()
    lost = 0
    for i in range(n, len(y) - n, n):
        if rng.random() < anteil:
            y[i:i + n] = y[i - n:i] if plc else 0.0
            lost += 1
    return y, lost


def rauschen(x: np.ndarray, snr_db: float, rng) -> np.ndarray:
    p = np.mean(x[np.abs(x) > 0.01] ** 2) if np.any(np.abs(x) > 0.01) else np.mean(x ** 2)
    noise = rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x)).astype(np.float32)
    return x + noise


def simulate(audio16k: np.ndarray, k: Kanal) -> tuple[np.ndarray, dict]:
    """16-kHz-Audio durch den Telefonkanal schicken → wieder 16 kHz (für Whisper) + Infos."""
    rng = np.random.default_rng(k.seed)
    csr = CODECS[k.codec][1]
    x = audio16k.astype(np.float32)
    if csr == 8000:
        if k.band:
            x = bandpass(x, SR)
        x = resample_poly(x, 1, 2).astype(np.float32)
    elif k.band:                               # G.722: wideband-Band statt Telefonband
        x = bandpass(x, SR, 50, 7000)
    x = codec_roundtrip(x, csr, k.codec)
    x, lost = paketverlust(x, csr, k.verlust, k.plc, rng)
    if k.snr_db is not None:
        x = rauschen(x, k.snr_db, rng)
    if csr == 8000:
        x = resample_poly(x, 2, 1).astype(np.float32)
    x = np.clip(x, -1, 1)
    return x[: len(audio16k)], {"pakete_verloren": lost, "abtastrate_kanal": csr}


def wer(ref: str, hyp: str) -> float:
    """Word error rate über Levenshtein auf Wortebene (Satzzeichen/Großschreibung ignoriert)."""
    norm = lambda s: "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in s).split()
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / max(1, len(r))
