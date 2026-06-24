# src/api.py
# REST API + simple UI for the galaxy classifier.
# Run:  python src/api.py
# Open: http://localhost:8000          ← simple drag-and-drop UI
#       http://localhost:8000/docs     ← full API explorer

import os
import io
from contextlib import asynccontextmanager

import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

from model import GalaxyClassifier
from uncertainty import mc_predict
from dataset import IDX_TO_MAIN, MAIN_CLASSES

CHECKPOINT        = os.path.join("models", "best_model.pt")
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", None)

PREPROCESS = T.Compose([
    T.Resize((224, 224)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if os.path.exists(CHECKPOINT):
        m    = GalaxyClassifier().to(DEVICE)
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
        m.load_state_dict(ckpt["model_state"])
        model = m
        print(f"Model loaded on {DEVICE}  epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f}")
    else:
        print(f"No checkpoint at {CHECKPOINT} — run train.py first.")
    yield

app = FastAPI(
    title="Galaxy Morphological Classifier",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


# ── Response schema ────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    main_class:           str
    main_confidence:      float
    main_probs:           dict           # {class: probability}
    subclass:             str
    subclass_confidence:  float
    subclass_probs:       dict           # only valid subclasses for predicted class
    predictive_entropy:   float
    aleatoric_entropy:    float
    epistemic_mi:         float
    uncertainty_label:    str
    explanation:          Optional[str] = None


# ── Optional LLM explanation ───────────────────────────────────────────────────
def get_explanation(result) -> Optional[str]:
    if not ANTHROPIC_API_KEY:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        sub_note = (
            f"Subclass: {result.subclass} ({result.subclass_confidence:.0%})"
            if result.subclass not in ("S0", "Irr")
            else f"No further subclassification (class is {result.subclass})"
        )
        msg = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=200,
            messages=[{"role": "user", "content": (
                f"A galaxy image was classified by an automated system. "
                f"Explain in 2–3 plain-English sentences for a non-astronomer. "
                f"Be honest about uncertainty.\n\n"
                f"Main class: {result.main_class} ({result.main_confidence:.0%})\n"
                f"{sub_note}\n"
                f"Uncertainty: {result.uncertainty_label}\n"
                f"Epistemic (more data would help): {result.epistemic_mi:.3f}\n"
                f"Aleatoric (image is inherently ambiguous): {result.aleatoric_entropy:.3f}"
            )}]
        )
        return msg.content[0].text
    except Exception as e:
        print(f"LLM explanation failed (non-fatal): {e}")
        return None


# ── Simple drag-and-drop UI ────────────────────────────────────────────────────
UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Galaxy Classifier</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0a0a1a; color: #e0e0ff; min-height: 100vh; }
  header { background: linear-gradient(135deg, #1a1a3e, #0d0d2b);
           padding: 2rem; text-align: center; border-bottom: 1px solid #2a2a5a; }
  header h1 { font-size: 1.8rem; color: #7b9fff; letter-spacing: 2px; }
  header p  { color: #8888bb; margin-top: 0.4rem; font-size: 0.9rem; }
  .container { max-width: 860px; margin: 2rem auto; padding: 0 1.5rem; }

  .drop-zone {
    border: 2px dashed #3a3a7a; border-radius: 12px;
    padding: 3rem 2rem; text-align: center; cursor: pointer;
    transition: all 0.2s; background: #0f0f2a;
  }
  .drop-zone:hover, .drop-zone.active { border-color: #7b9fff; background: #141432; }
  .drop-zone input { display: none; }
  .drop-zone .icon { font-size: 3rem; margin-bottom: 1rem; }
  .drop-zone p { color: #8888bb; }
  .drop-zone .hint { font-size: 0.8rem; margin-top: 0.5rem; color: #555588; }

  #preview { max-width: 300px; max-height: 300px; border-radius: 8px;
             display: none; margin: 1.5rem auto; border: 1px solid #2a2a5a; }

  .btn { background: #3a4aff; color: white; border: none; padding: 0.75rem 2rem;
         border-radius: 8px; font-size: 1rem; cursor: pointer; width: 100%;
         margin-top: 1rem; transition: background 0.2s; }
  .btn:hover { background: #5a6aff; }
  .btn:disabled { background: #2a2a5a; cursor: not-allowed; }

  #result { margin-top: 2rem; display: none; }

  .card { background: #0f0f2a; border: 1px solid #2a2a5a; border-radius: 12px;
          padding: 1.5rem; margin-bottom: 1rem; }
  .card h3 { color: #7b9fff; font-size: 0.75rem; letter-spacing: 2px;
             text-transform: uppercase; margin-bottom: 1rem; }

  .main-pred { display: flex; align-items: center; gap: 1rem; }
  .class-name { font-size: 2rem; font-weight: bold; color: #fff; }
  .conf-badge { background: #1a3aff; padding: 0.3rem 0.8rem; border-radius: 20px;
                font-size: 0.9rem; color: #fff; }

  .prob-row { display: flex; align-items: center; gap: 0.75rem; margin: 0.4rem 0; }
  .prob-label { width: 100px; font-size: 0.85rem; color: #aaa; text-align: right; }
  .prob-bar-bg { flex: 1; background: #1a1a3a; border-radius: 4px; height: 10px; }
  .prob-bar { height: 10px; border-radius: 4px; background: #3a4aff;
              transition: width 0.4s ease; }
  .prob-val { width: 45px; font-size: 0.8rem; color: #8888bb; }

  .sub-row { display: flex; justify-content: space-between; align-items: center;
             padding: 0.35rem 0; border-bottom: 1px solid #1a1a3a; }
  .sub-row:last-child { border-bottom: none; }
  .sub-name { font-size: 0.9rem; }
  .sub-conf { font-size: 0.85rem; color: #7b9fff; }

  .unc-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; }
  .unc-item { text-align: center; }
  .unc-val  { font-size: 1.5rem; font-weight: bold; color: #7b9fff; }
  .unc-label-sm { font-size: 0.75rem; color: #8888bb; margin-top: 0.2rem; }
  .unc-badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 12px;
               font-size: 0.8rem; margin-top: 0.5rem; }
  .very-confident   { background: #1a4a1a; color: #4aff4a; }
  .confident        { background: #1a3a1a; color: #8aff8a; }
  .uncertain        { background: #3a3a1a; color: #ffff4a; }
  .very-uncertain   { background: #3a2a1a; color: #ffaa4a; }
  .maximally-uncertain { background: #3a1a1a; color: #ff4a4a; }

  .explanation { font-size: 0.9rem; line-height: 1.6; color: #c0c0e0;
                 font-style: italic; }

  .loading { text-align: center; padding: 2rem; color: #8888bb; }
  .spinner { width: 40px; height: 40px; border: 3px solid #2a2a5a;
             border-top-color: #7b9fff; border-radius: 50%;
             animation: spin 0.8s linear infinite; margin: 0 auto 1rem; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .error-box { background: #2a1a1a; border: 1px solid #5a2a2a; border-radius: 8px;
               padding: 1rem; color: #ff8888; }
</style>
</head>
<body>
<header>
  <h1>🔭 Galaxy Morphological Classifier</h1>
  <p>Bayesian CNN with MC Dropout uncertainty quantification</p>
</header>
<div class="container">
  <div class="drop-zone" id="dropZone">
    <input type="file" id="fileInput" accept="image/*,.fits,.fit,.tiff,.tif">
    <div class="icon">🌌</div>
    <p>Drop a galaxy image here or click to browse</p>
    <p class="hint">Accepts TIFF, JPG, PNG &nbsp;·&nbsp; Image is resized to 224×224 internally</p>
  </div>
  <img id="preview">
  <button class="btn" id="classifyBtn" disabled>Classify Galaxy</button>

  <div id="result"></div>
</div>

<script>
const dropZone   = document.getElementById('dropZone');
const fileInput  = document.getElementById('fileInput');
const preview    = document.getElementById('preview');
const btn        = document.getElementById('classifyBtn');
const resultDiv  = document.getElementById('result');

let selectedFile = null;

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('active'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('active'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('active');
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });

function setFile(file) {
  selectedFile = file;
  btn.disabled = false;
  resultDiv.style.display = 'none';
  resultDiv.innerHTML = '';
  const url = URL.createObjectURL(file);
  preview.src = url;
  preview.style.display = 'block';
}

btn.addEventListener('click', async () => {
  if (!selectedFile) return;
  btn.disabled = true;
  resultDiv.style.display = 'block';
  resultDiv.innerHTML = '<div class="loading"><div class="spinner"></div>Running 50 MC Dropout passes...</div>';

  const fd = new FormData();
  fd.append('file', selectedFile);

  try {
    const res  = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Prediction failed');
    renderResult(data);
  } catch (err) {
    resultDiv.innerHTML = '<div class="error-box">Error: ' + err.message + '</div>';
  } finally {
    btn.disabled = false;
  }
});

function pct(v) { return (v * 100).toFixed(1) + '%'; }

function renderResult(d) {
  const uncClass = d.uncertainty_label.replace(/ /g, '-');

  // Main class probability bars
  const mainProbsHtml = Object.entries(d.main_probs)
    .sort((a,b) => b[1]-a[1])
    .map(([cls, p]) => `
      <div class="prob-row">
        <span class="prob-label">${cls}</span>
        <div class="prob-bar-bg"><div class="prob-bar" style="width:${p*100}%"></div></div>
        <span class="prob-val">${pct(p)}</span>
      </div>`).join('');

  // Subclass rows — only if meaningful (not S0 / Irr)
  let subHtml = '';
  if (d.subclass === 'S0' || d.subclass === 'Irr') {
    subHtml = `<p style="color:#8888bb;font-size:0.85rem;">
      No further subclassification for ${d.main_class} galaxies
      (${d.subclass} — ${pct(d.subclass_confidence)})
    </p>`;
  } else {
    const rows = Object.entries(d.subclass_probs)
      .sort((a,b) => b[1]-a[1])
      .map(([sub, p]) => `
        <div class="sub-row">
          <span class="sub-name">${sub}</span>
          <div class="prob-bar-bg" style="flex:1;margin:0 1rem;">
            <div class="prob-bar" style="width:${p*100}%;background:#5a3aff;"></div>
          </div>
          <span class="sub-conf">${pct(p)}</span>
        </div>`).join('');
    subHtml = rows;
  }

  const expHtml = d.explanation
    ? `<div class="card"><h3>Plain-language explanation</h3><p class="explanation">${d.explanation}</p></div>`
    : '';

  resultDiv.innerHTML = `
    <div class="card">
      <h3>Classification</h3>
      <div class="main-pred">
        <span class="class-name">${d.main_class.charAt(0).toUpperCase() + d.main_class.slice(1)}</span>
        <span class="conf-badge">${pct(d.main_confidence)} confident</span>
      </div>
      <div style="margin-top:1rem;">${mainProbsHtml}</div>
    </div>

    <div class="card">
      <h3>Subclass Prediction — ${d.main_class}</h3>
      <div style="margin-bottom:0.5rem;font-size:0.95rem;">
        Predicted: <strong style="color:#7b9fff">${d.subclass}</strong>
        &nbsp;(${pct(d.subclass_confidence)})
      </div>
      ${subHtml}
    </div>

    <div class="card">
      <h3>Uncertainty Decomposition (MC Dropout, 50 passes)</h3>
      <div class="unc-grid">
        <div class="unc-item">
          <div class="unc-val">${d.predictive_entropy.toFixed(3)}</div>
          <div class="unc-label-sm">Predictive Entropy<br>H[y|x] — total</div>
        </div>
        <div class="unc-item">
          <div class="unc-val">${d.aleatoric_entropy.toFixed(3)}</div>
          <div class="unc-label-sm">Aleatoric<br>image is ambiguous</div>
        </div>
        <div class="unc-item">
          <div class="unc-val">${d.epistemic_mi.toFixed(3)}</div>
          <div class="unc-label-sm">Epistemic MI<br>needs more data</div>
        </div>
      </div>
      <div style="text-align:center;margin-top:1rem;">
        <span class="unc-badge ${uncClass}">${d.uncertainty_label}</span>
      </div>
    </div>

    ${expHtml}
  `;
  resultDiv.style.display = 'block';
}
</script>
</body>
</html>"""


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def ui():
    return UI_HTML


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "explanation_available": ANTHROPIC_API_KEY is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Model not loaded — run train.py first.")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Cannot read image. Use TIFF, JPG, or PNG.")

    if img.mode not in ('RGB', 'L', 'RGBA'):
        arr = np.array(img, dtype=np.float32)
        mx  = arr.max()
        arr = (arr / mx * 255).astype(np.uint8) if mx > 0 else arr.astype(np.uint8)
        img = Image.fromarray(arr, mode='L')
    if img.mode == 'RGBA':
        img = img.convert('RGB')

    tensor = PREPROCESS(img).unsqueeze(0)
    result = mc_predict(model, tensor, DEVICE)
    explanation = get_explanation(result)

    return PredictionResponse(
        main_class          = result.main_class,
        main_confidence     = round(result.main_confidence, 4),
        main_probs          = {IDX_TO_MAIN[i]: round(p, 4) for i, p in enumerate(result.main_probs)},
        subclass            = result.subclass,
        subclass_confidence = round(result.subclass_confidence, 4),
        subclass_probs      = result.subclass_probs,
        predictive_entropy  = round(result.predictive_entropy, 4),
        aleatoric_entropy   = round(result.aleatoric_entropy, 4),
        epistemic_mi        = round(result.epistemic_mi, 4),
        uncertainty_label   = result.uncertainty_label,
        explanation         = explanation,
    )


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
