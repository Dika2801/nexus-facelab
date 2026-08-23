import os
import io
import tempfile
from pathlib import Path

import gradio as gr
import replicate
from PIL import Image, ImageOps

APP_NAME = "NEXUS FaceLab"
MODEL = os.getenv("FACE_SWAP_MODEL", "cdingram/face-swap")
MAX_DIM = int(os.getenv("MAX_IMAGE_DIM", "2048"))
MAX_MB = float(os.getenv("MAX_IMAGE_MB", "12"))

CSS = """
:root {
  --bg: #090a12;
  --panel: #111321;
  --panel2: #171a2b;
  --line: rgba(255,255,255,.09);
  --text: #f5f7ff;
  --muted: #a9afc4;
  --accent: #8b7cff;
  --accent2: #5ee7d3;
}
.gradio-container {
  max-width: 1120px !important;
  margin: auto !important;
  background: var(--bg) !important;
  color: var(--text) !important;
}
body {
  background:
    radial-gradient(circle at 20% 0%, rgba(139,124,255,.14), transparent 32%),
    radial-gradient(circle at 90% 10%, rgba(94,231,211,.08), transparent 28%),
    var(--bg) !important;
}
.hero {
  padding: 28px 8px 16px;
}
.brand {
  display:flex;
  align-items:center;
  gap:12px;
}
.logo {
  width:48px;height:48px;border-radius:16px;
  display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#8b7cff,#5ee7d3);
  color:#080910;font-size:23px;font-weight:900;
  box-shadow:0 10px 35px rgba(139,124,255,.25);
}
h1 { margin:0 !important; font-size:30px !important; }
.subtitle { color:var(--muted); margin-top:7px; font-size:14px; }
.card {
  border:1px solid var(--line);
  background:rgba(17,19,33,.82);
  border-radius:22px;
  padding:18px;
  box-shadow:0 20px 60px rgba(0,0,0,.20);
}
.step {
  display:flex; gap:9px; align-items:center; margin-bottom:9px;
  color:#e8eaff; font-weight:700;
}
.badge {
  width:25px;height:25px;border-radius:9px;
  background:rgba(139,124,255,.16);
  color:#b9b0ff; display:inline-flex;align-items:center;justify-content:center;
  font-size:12px;
}
.tip {
  border:1px solid rgba(94,231,211,.14);
  background:rgba(94,231,211,.045);
  color:#c9fff7; border-radius:16px; padding:12px 14px;
  font-size:13px; line-height:1.5;
}
button.primary {
  border-radius:15px !important;
  min-height:52px !important;
  font-weight:800 !important;
  background:linear-gradient(135deg,#8b7cff,#5d51d9) !important;
}
footer { display:none !important; }
"""

def load_and_normalize(path):
    if not path:
        raise gr.Error("Upload gambar terlebih dahulu.")
    p = Path(path)
    if not p.exists():
        raise gr.Error("File gambar tidak ditemukan.")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > MAX_MB:
        raise gr.Error(f"Ukuran gambar terlalu besar. Maksimum {MAX_MB:.0f} MB.")

    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((MAX_DIM, MAX_DIM), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=96, optimize=True)
            return buf.getvalue()
    except Exception as exc:
        raise gr.Error(f"Gambar tidak valid: {exc}")

def save_output(data):
    # Replicate SDK v1 returns FileOutput; older versions may return a list/URL.
    if isinstance(data, (list, tuple)):
        if not data:
            raise RuntimeError("Model tidak mengembalikan hasil.")
        data = data[0]

    if hasattr(data, "read"):
        raw = data.read()
    elif isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        import requests
        r = requests.get(data, timeout=120)
        r.raise_for_status()
        raw = r.content
    else:
        url = getattr(data, "url", None)
        if not url:
            raise RuntimeError("Format output model tidak dikenali.")
        import requests
        r = requests.get(str(url), timeout=120)
        r.raise_for_status()
        raw = r.content

    out = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    out.write(raw)
    out.close()
    return out.name

def face_swap(source_path, target_path, progress=gr.Progress()):
    if not os.getenv("REPLICATE_API_TOKEN"):
        raise gr.Error(
            "REPLICATE_API_TOKEN belum disetel. Tambahkan token di Hugging Face "
            "Settings → Secrets and variables → Secrets."
        )

    source = load_and_normalize(source_path)
    target = load_and_normalize(target_path)

    progress(0.12, desc="Menyiapkan gambar…")

    source_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    target_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    source_file.write(source); source_file.close()
    target_file.write(target); target_file.close()

    try:
        progress(0.25, desc="Menganalisis wajah…")
        with open(source_file.name, "rb") as sf, open(target_file.name, "rb") as tf:
            result = replicate.run(
                MODEL,
                input={
                    "swap_image": sf,
                    "input_image": tf,
                },
            )

        progress(0.92, desc="Menyempurnakan hasil…")
        output_path = save_output(result)
        progress(1.0, desc="Selesai")
        return output_path
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "authentication" in msg.lower():
            msg = "Token Replicate tidak valid atau belum aktif."
        elif "429" in msg or "throttl" in msg.lower():
            msg = "Replicate sedang membatasi request. Coba lagi beberapa saat."
        raise gr.Error(f"Face swap gagal: {msg}")
    finally:
        for p in (source_file.name, target_file.name):
            try:
                os.unlink(p)
            except OSError:
                pass

with gr.Blocks(css=CSS, title=APP_NAME, theme=gr.themes.Base()) as demo:
    gr.HTML("""
    <div class="hero">
      <div class="brand">
        <div class="logo">N</div>
        <div>
          <h1>NEXUS FaceLab</h1>
          <div class="subtitle">AI Face Swap • natural blending • high-resolution workflow</div>
        </div>
      </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML('<div class="step"><span class="badge">1</span> Wajah sumber</div>')
            source = gr.Image(
                type="filepath",
                label="Foto wajah yang ingin dipakai",
                sources=["upload", "webcam"],
                height=360,
            )
            gr.HTML('<div class="tip">Gunakan foto wajah yang tajam, terang, dan tidak tertutup rambut/kacamata. Wajah menghadap kamera biasanya memberi hasil paling konsisten.</div>')

        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML('<div class="step"><span class="badge">2</span> Foto target</div>')
            target = gr.Image(
                type="filepath",
                label="Foto tempat wajah akan dipasang",
                sources=["upload", "webcam"],
                height=360,
            )
            gr.HTML('<div class="tip">Semakin mirip sudut wajah, pencahayaan, dan resolusi kedua foto, semakin natural hasil akhirnya.</div>')

    with gr.Row():
        run_btn = gr.Button("✨  Buat Face Swap Natural", variant="primary", elem_classes="primary")

    with gr.Column(elem_classes="card"):
        gr.HTML('<div class="step"><span class="badge">3</span> Hasil</div>')
        result = gr.Image(label="NEXUS Result", type="filepath", height=620)
        gr.Markdown(
            "**Catatan:** gunakan hanya foto yang Anda miliki atau yang Anda punya izin untuk edit. "
            "Jangan gunakan hasil untuk menipu, impersonasi, atau merugikan orang lain."
        )

    run_btn.click(face_swap, inputs=[source, target], outputs=result)

if __name__ == "__main__":
    demo.queue(max_size=16).launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
